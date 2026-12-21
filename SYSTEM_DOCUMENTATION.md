# kilo-swarm N-AI v8 — Complete System Documentation

**Version:** 8.0  
**Date:** 2026-12-19  
**Status:** ~90% functional (auto-initialize bug in `achieve()`)

---

## 🏗️ System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        kilo-swarm N-AI v8 Architecture                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │   User Goal  │───▶│ AutoPlanner  │───▶│ AutoExecutor │───▶│  Result  │  │
│  │  (natural    │    │  (17 engines)│    │ (parallel,   │    │ + Learn  │  │
│  │   language)  │    │              │    │  self-correct)│    │          │  │
│  └──────────────┘    └──────┬───────┘    └──────┬───────┘    └──────────┘  │
│                             │                   │                            │
│                    ┌────────┴────────┐   ┌──────┴──────┐                    │
│                    │  Tool Registry  │   │   Budget    │                    │
│                    │  (unified: MCP, │   │  Manager    │                    │
│                    │  local, skills, │   │  (tokens,   │                    │
│                    │  reasoning,     │   │   cost,     │                    │
│                    │  rag, etc.)     │   │   API calls)│                    │
│                    └────────┬────────┘   └──────┬──────┘                    │
│                             │                   │                            │
│              ┌──────────────┼──────────────┐   │                            │
│              ▼              ▼              ▼   ▼                            │
│       ┌─────────────┐ ┌───────────┐ ┌─────────────┐ ┌─────────────────┐   │
│       │   Memory    │ │Observability│ │  Security   │ │  MCP Servers    │   │
│       │ (episodic,  │ │ (traces,    │ │ (prompt inj,│ │ (10 servers:   │   │
│       │  semantic,  │ │  metrics,   │ │  RAG ACL,   │ │  context7,     │   │
│       │  procedural)│ │  logs)      │ │  sandbox,   │ │  filesystem,   │   │
│       └─────────────┘ └─────────────┘ └─────────────┘ │  playwright,   │   │
│                                                      │  search, etc.) │   │
│                                                      └─────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Directory Structure

```
/mnt/DATA/sendiri/Making-Ai/AI-swarm/
├── automation_core/          # 🎯 MAIN ORCHESTRATION (10 files)
│   ├── automation.py         # KiloSwarmAutomation - main entry point
│   ├── registry.py           # Unified ToolRegistry (MCP + local + skills)
│   ├── planner.py            # AutoPlanner (17 reasoning engines)
│   ├── executor.py           # AutoExecutor (parallel, self-correct)
│   ├── memory.py             # AgentMemory (SQLite + vector)
│   ├── budget.py             # BudgetManager (tokens, cost, API calls)
│   ├── observability.py      # Observability (traces, metrics, OTLP)
│   ├── mcp_auto.py           # MCPAutoDiscovery (scan, start, health)
│   ├── config.py             # AutomationConfig
│   └── __init__.py
│
├── reasoning/                # 🧠 17 REASONING ENGINES (18 files)
│   ├── reasoning_engine.py   # Base class
│   ├── cot_engine.py         # Chain-of-Thought
│   ├── tot_engine.py         # Tree-of-Thoughts
│   ├── got_engine.py         # Graph-of-Thoughts
│   ├── sot_engine.py         # Skeleton-of-Thought
│   ├── react_engine.py       # ReAct (Thought→Action→Observation)
│   ├── reflexion.py          # Reflexion + Self-Refine
│   ├── step_back.py          # Step-Back Prompting
│   ├── cove.py               # Chain-of-Verification
│   ├── cod.py                # Chain-of-Density
│   ├── least_to_most.py      # Least-to-Most
│   ├── structured_output.py  # JSON Schema / Pydantic constrained
│   ├── persona_framing.py    # Role/persona + negative constraints
│   ├── context_anchoring.py  # Anti Lost-in-the-Middle
│   ├── meta_prompting.py     # DSPy/TextGrad style optimization
│   ├── contrastive_decoding.py # Self-consistency voting
│   └── reasoning_trace.py    # Structured trace logging (JSONL)
│
├── rag/                      # 📚 RAG PIPELINE (14 files)
│   ├── hybrid_search.py      # Dense (BGE) + Sparse (BM25) + RRF
│   ├── cross_encoder_rerank.py # BGE-Reranker / Cohere / ColBERT
│   ├── multi_query.py        # Query expansion, decomposition, HyDE
│   ├── ast_chunker.py        # AST-aware code chunking (tree-sitter)
│   ├── parent_document.py    # Parent-Document retriever + Small-to-Big
│   ├── late_chunking.py      # Late chunking for long docs
│   ├── graphrag.py           # GraphRAG (Graphiti/Neo4j)
│   ├── agentic_rag.py        # Self-RAG / CRAG (ReAct loop)
│   ├── contextual_retrieval.py # Anthropic-style contextual embeddings
│   ├── metadata_filter.py    # Time-decay, metadata filtering
│   ├── context_compression.py # LLMLingua + selective context
│   ├── prompt_cache.py       # Prefix caching (Redis + vLLM)
│   ├── rag_pipeline.py       # Unified orchestration
│   └── __init__.py
│
├── orchestration/            # 🤖 MULTI-AGENT PATTERNS (13 files)
│   ├── model_router.py       # Semantic + complexity routing
│   ├── cascade_router.py     # Cost/quality cascade with escalation
│   ├── map_reduce.py         # Map-Reduce (asyncio + semaphore)
│   ├── speculative_exec.py   # Speculative tool pre-fetching
│   ├── adversarial_debate.py # Generator-Critic multi-round
│   ├── ensemble_voting.py    # Blind ensemble + LLM-as-Judge
│   ├── hierarchical_supervisor.py # LangGraph-style supervisor
│   ├── state_machine.py      # Cyclic graph workflows
│   ├── swarm_handoff.py      # Decentralized swarm handoff
│   ├── pal_executor.py       # Program-Aided Language (Python sandbox)
│   ├── moa.py                # Mixture-of-Agents (layers)
│   ├── orchestrator.py       # Unified pattern coordinator
│   └── __init__.py
│
├── inference/                # ⚡ INFERENCE ENGINE (4 files)
│   ├── dynamic_sampling.py   # Adaptive temp/top-p/min-p
│   ├── constrained_decoding.py # GBNF/Regex/CFG (Outlines)
│   ├── penalty_tuning.py     # Auto penalty tuning
│   └── __init__.py
│
├── training/                 # 🏋️ FINE-TUNING PIPELINE (7 files)
│   ├── training_pipeline.py  # Data → config → train → eval → export
│   ├── data_pipeline.py      # Preprocessing, tokenization, packing
│   ├── experiment_tracking.py # W&B, MLflow, TensorBoard
│   ├── synthetic_data.py     # Rejection sampling, evol-instruct
│   ├── distillation.py       # Knowledge Distillation
│   ├── model_merging.py      # SLERP/TIES/DARE (mergekit)
│   └── __init__.py
│
├── evaluation/               # ✅ EVALUATION & GUARDRAILS (8 files)
│   ├── auto_evals.py         # Golden dataset regression
│   ├── guardrails.py         # NeMo Guardrails + Llama Guard
│   ├── hallucination_check.py # RAGAS + TruLens
│   ├── semantic_cache.py     # GPTCache/Redis embedding lookup
│   ├── telemetry.py          # OpenTelemetry (traces, metrics, logs)
│   ├── ab_testing.py         # A/B prompt/model with stats
│   ├── eval_harness.py       # Unified runner (HTML/JSON reports)
│   └── __init__.py
│
├── test_time_compute/        # 🔄 TEST-TIME SCALING (6 files)
│   ├── best_of_n.py          # Best-of-N with PRM/ORM verification
│   ├── verifier_guided.py    # Step-level verification + backtracking
│   ├── recursive_refine.py   # Critique→revise→verify iterative
│   ├── adaptive_compute.py   # Dynamic thinking budget per query
│   ├── weighted_voting.py    # Calibrated majority voting
│   └── __init__.py
│
├── memory/                   # 💾 LONG-TERM MEMORY (6 files)
│   ├── episodic_memory.py    # Timestamped events (vector + SQL)
│   ├── semantic_memory.py    # KG + vector, entity deduplication
│   ├── procedural_memory.py  # Code patterns, tool sequences
│   ├── memory_decay.py       # Time/access decay, simhash dedup
│   ├── scratchpad.py         # Cross-session state, checkpoints
│   └── __init__.py
│
├── multimodal/               # 🖼️ MULTIMODAL (3 files)
│   ├── ocr_layout.py         # Docling/Marker OCR + layout
│   ├── multimodal_embed.py   # ColPali/ColQwen late-interaction
│   └── __init__.py
│
├── tool_use/                 # 🔧 TOOL USE (6 files)
│   ├── parallel_tools.py     # asyncio.gather + semaphore
│   ├── code_act.py           # Code-Act (Python sandbox)
│   ├── tool_rag.py           # Semantic tool discovery
│   ├── tool_minification.py  # Schema minification
│   ├── idempotency.py        # Idempotency keys + dry-run
│   └── __init__.py
│
├── security/                 # 🛡️ SECURITY (4 files)
│   ├── prompt_injection.py   # Lakera + Prompt Guard + ONNX
│   ├── dual_llm.py           # Dual-LLM quarantine
│   ├── red_teaming.py        # Garak + PyRIT + custom
│   └── __init__.py
│
├── data_eng/                 # 📊 DATA ENGINEERING (9 files)
│   ├── token_efficient.py    # TOML/YAML/MD tables vs JSON
│   ├── minification.py       # AST-preserving code minification
│   ├── deduplication.py      # MinHash/LSH (datasketch)
│   ├── decontamination.py    # Benchmark leakage cleaning
│   ├── curriculum.py         # Difficulty scoring, easy→hard
│   ├── chat_template.py      # Model-specific Jinja2 templates
│   ├── tokenizer_expansion.py # BPE merge, special tokens
│   ├── counterfactual.py     # Edge-case augmentation
│   └── __init__.py
│
├── edge/                     # 🌐 EDGE/DISTRIBUTED (3 files)
│   ├── api_gateway.py        # LiteLLM multi-provider gateway
│   ├── zdr_routing.py        # Zero-Data-Retention enforcement
│   └── __init__.py
│
├── os_control/               # 💻 OS-LEVEL CONTROL (13 files)
│   ├── pty_shell.py          # Async PTY (ptyprocess + asyncio)
│   ├── daemon_manager.py     # systemd/user service mgmt
│   ├── window_manager.py     # X11/Wayland/Win32/macOS
│   ├── clipboard_monitor.py  # pyperclip/wl-clipboard
│   ├── notifications.py      # notify2/pystray
│   ├── system_telemetry.py   # CPU/RAM/GPU/Battery (psutil)
│   ├── fs_watcher.py         # inotify/fsevents (watchdog)
│   ├── audio_io.py           # pyaudio + VAD + wake-word
│   ├── keyboard_macros.py    # ydotool/xdotool/pyautogui
│   ├── screen_capture.py     # mss + ffmpeg recording
│   ├── network_tunnels.py    # SSH/port forwarding (paramiko)
│   ├── dotfiles_env.py       # git bare repo + systemd
│   └── __init__.py
│
├── browser/                  # 🌐 BROWSER AUTOMATION (11 files)
│   ├── browser_profiles.py   # Persistent profiles + cookies
│   ├── cdp_injection.py      # Chrome DevTools Protocol
│   ├── dom_distillation.py   # Accessibility tree → semantic HTML
│   ├── network_intercept.py  # Playwright + mitmproxy
│   ├── storage_persistence.py # Encrypted cookie/LS/SS storage
│   ├── multi_tab_scraper.py  # Parallel tabs with pooling
│   ├── visual_grounding.py   # OmniParser/Florence-2
│   ├── captcha_simulation.py # Human-like behavior (stealth)
│   ├── auto_form_fill.py     # Form detection + fill
│   ├── extension_bridge.py   # MV3 extension messaging
│   ├── visual_browser.py     # 🆕 Visual browser (screenshots, elements)
│   └── __init__.py
│
├── autonomous/               # 🤖 AUTONOMOUS LOOPS (11 files)
│   ├── ooda_loop.py          # Observe-Orient-Decide-Act
│   ├── htn_planner.py        # Hierarchical Task Network (SHOP2)
│   ├── dynamic_replanner.py  # Self-healing ReAct + Reflection
│   ├── subagent_spawner.py   # Fork-join subagents
│   ├── async_task_queue.py   # Redis/RQ/Celery background queues
│   ├── proactive_heartbeat.py # APScheduler + predicates
│   ├── curiosity_explorer.py # Novelty search + info gain
│   ├── skill_synthesis.py    # Agent writes reusable skills
│   ├── blackboard.py         # Redis pub/sub shared blackboard
│   ├── confidence_escalation.py # Risk-tiered HITL
│   └── __init__.py
│
├── workflows/                # 🔄 WORKFLOW AUTOMATION (9 files)
│   ├── webhook_listener.py   # FastAPI + n8n/Activepieces/Temporal
│   ├── local_ipc.py          # Unix sockets + gRPC
│   ├── office_automation.py  # LibreOffice + Pandoc + PyMuPDF
│   ├── email_calendar.py     # IMAP/SMTP + Matrix + Telegram
│   ├── git_worktree_iso.py   # Isolated worktrees per agent
│   ├── ide_hooks.py          # VS Code/Neovim/Zed LSP/DAP
│   ├── db_migration.py       # Alembic/Django migrations
│   ├── ci_cd_orchestrator.py # GitHub Actions/GitLab CI
│   └── __init__.py
│
├── protocols/                # 📡 AGENT PROTOCOLS (4 files)
│   ├── mcp_server.py         # MCP stdio/SSE + capabilities
│   ├── a2a_protocol.py       # A2A v1 (agent card, task, push)
│   ├── acp_protocol.py       # ACP (conversation, handoff)
│   ├── openai_swarm.py       # OpenAI Swarm/Responses API
│   ├── otel_agents.py        # OTEL semantic conventions
│   ├── wasi_sandbox.py       # WASI (wasmtime/wasmer)
│   └── __init__.py
│
├── prompt_security/          # 🔒 PROMPT INJECTION (9 files)
│   ├── instruction_data_sep.py   # XML/markdown + HMAC boundaries
│   ├── spotlighting.py           # Datamarking with ⚠️ prefixes
│   ├── injection_classifier.py   # Multi-layer (Lakera + ONNX)
│   ├── indirect_sanitizer.py     # Web/email/PDF sanitization
│   ├── dual_llm_quarantine.py    # Privileged ↔ untrusted
│   ├── canary_tokens.py          # Honeytokens + DNS/HTTP exfil
│   ├── unicode_stripper.py       # Homoglyph/Base64 strip
│   ├── context_integrity.py      # Merkle tree context hashing
│   └── __init__.py
│
├── rag_security/             # 🛡️ RAG SECURITY (8 files)
│   ├── rag_acl.py            # OPA/Casbin document-level ACL
│   ├── pii_scrubber.py       # Presidio NER + custom recognizers
│   ├── inversion_defense.py  # Noise injection + dimension reduction
│   ├── poisoning_detection.py # Isolation Forest anomaly detection
│   ├── tenant_isolation.py   # Row-level security + namespaces
│   ├── ephemeral_index.py    # FAISS/HNSWlib in-memory TTL
│   ├── provenance_signing.py # COSE/DSSE + sigstore
│   └── __init__.py
│
├── sandbox_security/         # 📦 SANDBOX SECURITY (5 files)
│   ├── risk_tiering.py       # Read-only auto / write confirm / delete HITL
│   ├── ast_parser.py         # Shell AST + metachar injection detection
│   ├── circuit_breaker.py    # Token bucket + budget + loop detection
│   ├── mcp_signing.py        # cosign/sigstore + hash pinning
│   └── __init__.py
│
├── inference_security/       # 🔐 INFERENCE SECURITY (4 files)
│   ├── zdr_enforcement.py    # Provider allowlist + audit headers
│   ├── safetensors_only.py   # Reject .pt/.bin/.pkl, verify headers
│   ├── secret_scanner.py     # Gitleaks/TruffleHog on AI output
│   └── __init__.py
│
├── governance/               # 📋 AI GOVERNANCE (7 files)
│   ├── ai_bom.py             # SPDX/CycloneDX AI-BOM
│   ├── supply_chain_scan.py  # Syft + Grype + Trivy
│   ├── kill_switch.py        # Panic button (SIGKILL + network isolate)
│   ├── compliance_map.py     # OWASP Top 10 LLM / NIST AI RMF / ISO 42001
│   ├── red_teaming_auto.py   # CI-integrated automated red-teaming
│   ├── drift_detection.py    # Evidently/WhyLabs drift detection
│   └── __init__.py
│
├── mcp_security/             # 🔐 MCP DEEP SECURITY (6 files)
│   ├── mcp_tool_integrity.py     # SRI hash + in-toto layout
│   ├── confused_deputy.py        # Token binding per-MCP
│   ├── oauth_pkce_mcp.py         # OAuth 2.1 + PKCE per tool
│   ├── jsonrpc_validation.py     # Strict JSON Schema + payload cap
│   ├── a2a_crypto_signing.py     # Ed25519 + JWT ES256 + mTLS
│   └── __init__.py
│
├── self_healing/             # 🔄 RESILIENCE (6 files)
│   ├── durable_checkpointing.py  # SQLite WAL per-task state
│   ├── semantic_cache.py         # GPTCache/Redis cosine > 0.95
│   ├── quota_orchestrator.py     # Multi-provider failover + budget
│   ├── systemd_inhibit.py        # systemd-inhibit sleep prevention
│   ├── immutable_backup.py       # restic/borg encrypted append-only
│   └── __init__.py
│
├── ergonomics/               # 🎨 HUMAN-AI ERGONOMICS (4 files)
│   ├── desktop_hud.py        # Waybar/AGS/eww module
│   ├── crypto_ledger.py      # Daily digest (git diff + merkle + sigstore)
│   ├── progressive_trust.py  # RO → Sandbox → Supervised → Auto
│   └── __init__.py
│
├── mcp_servers/              # 🖥️ MCP SERVERS (10 servers)
│   ├── context7_mcp/         # Context7 docs lookup
│   ├── sequential_thinking_mcp/ # Step-by-step reasoning
│   ├── filesystem_ripgrep_mcp/ # glob + ripgrep search
│   ├── git_github_mcp/       # GitHub API (issues, PRs, repos)
│   ├── playwright_mcp/       # Browser automation (visual + CDP)
│   ├── search_mcp/           # Brave + Tavily + Exa + DDG
│   ├── database_mcp/         # PostgreSQL/MySQL/SQLite/Supabase
│   ├── vector_mcp/           # MongoDB/Redis/Qdrant vector ops
│   ├── memory_kg_mcp/        # Graphiti/Zep memory + KG
│   ├── google_drive_mcp/     # Google Drive file access
│   ├── unified_fs_mcp/       # Unified fs:// gdrive:// s3://
│   └── echo_server/          # Echo test server
│
├── skills/                   # 🛠️ SKILLS (auto-loaded from .kilo/skill/)
│   ├── ai-3d-pipeline/
│   ├── devops-deploy/
│   ├── db-architect/
│   ├── doc-generator/
│   ├── perf-optimizer/
│   ├── security-audit/
│   ├── test-automation/
│   └── youtube-downloader/
│
├── .kilo/
│   ├── skill/                # Skill manifests
│   ├── command/              # Custom commands
│   └── agent/                # Agent configs
│
├── browser_cli.py            # 🆕 WORKING VISUAL BROWSER CLI
├── SYSTEM_DOCUMENTATION.md   # This file
├── IMPLEMENTATION_SUMMARY.md
├── IMPLEMENTABILITY_FILTER.md
├── TASK_BREAKDOWN.md         # Original 285-task spec
├── swarm_mcp.py              # Legacy MCP tools (still works)
├── swarm_extra_tools.py      # Extra tools
└── requirements.txt          # Dependencies
```

---

## 🔑 Core Components Explained

### 1. KiloSwarmAutomation (`automation_core/automation.py`)

**Main entry point** — orchestrates the entire pipeline:

```python
automation = KiloSwarmAutomation()
await automation.initialize()  # REQUIRED - discovers tools, starts MCP

# Single goal achievement
result = await automation.achieve("create a REST API with auth")

# Streaming progress
async for step in automation.achieve_stream("refactor legacy code"):
    print(f"{step.step_id}: {step.tool} - {'OK' if step.success else 'FAIL'}")

# System status
status = automation.get_status()
history = automation.get_history(limit=10)
```

**Flow:** `goal` → `_build_planning_context` → `planner.create_plan` → `executor.execute` → `memory.remember` → `ExecutionResult`

---

### 2. AutoPlanner (`automation_core/planner.py`)

**17 reasoning engines** selectable by strategy:

| Engine | Use Case |
|--------|----------|
| `least_to_most` (default) | Decompose → solve subproblems → compose |
| `chain_of_thought` | Explicit step-by-step trace |
| `tree_of_thoughts` | BFS/DFS with backtracking |
| `graph_of_thoughts` | DAG with shared sub-thoughts |
| `react` | Thought → Action → Observation loop |
| `reflexion` | Verbal feedback → revision → verify |
| `step_back` | Abstract → reason → concretize |
| `chain_of_verification` | Generate questions → answer → revise |
| `chain_of_density` | Iterative summarization |
| `htn` | Hierarchical Task Network (SHOP2) |

**Plan format:**
```json
{
  "goal": "create a file /tmp/test.txt with content: hello",
  "steps": [
    {"id": "step_1", "tool": "local_arm_write_file", 
     "args": {"path": "/tmp/test.txt", "content": "hello"},
     "depends_on": [], "risk_level": "medium"}
  ],
  "estimated_total_tokens": 1000,
  "risk_level": "low"
}
```

---

### 3. Unified ToolRegistry (`automation_core/registry.py`)

**Auto-discovers from 5 sources:**
- **Local tools** (`swarm_mcp.py`): shell, git, db, websearch, http, vision, deploy
- **MCP servers** (10 servers): context7, filesystem, git, playwright, search, etc.
- **Skills** (`.kilo/skill/`): devops-deploy, db-architect, etc.
- **Reasoning engines** (17 engines)
- **RAG/Orchestration/Inference** modules

**ToolSpec:** `name, description, schema, source, capabilities[], cost_estimate`

---

### 4. AutoExecutor (`automation_core/executor.py`)

**Features:**
- Parallel execution via `plan.get_parallel_groups()` (dependency-aware)
- Retry with exponential backoff (configurable `max_retries=3`)
- Circuit breaker per tool (failures → open → half-open → closed)
- Budget checking before each step
- Self-correction: failure → critique → fix → retry
- Checkpointing every N steps (SQLite WAL)
- Progress callbacks for streaming

---

### 5. AgentMemory (`automation_core/memory.py`)

**Three memory types:**
- **Episodic**: timestamped events (vector + SQLite)
- **Semantic**: entities/relations (KG + vector, deduplication)
- **Procedural**: code patterns, tool sequences (embedding + exec trace)

**Features:** decay (time/access), simhash dedup, cross-session persistence, recall similar goals

---

### 6. BudgetManager (`automation_core/budget.py`)

**Limits:**
- `tokens_per_day`, `cost_per_day`, `api_calls_per_minute`
- Per-tool cost estimation
- Hard stop at limit, alert at 80%, pause at 95%
- Multi-provider quota orchestration (litellm integration)

---

### 7. Observability (`automation_core/observability.py`)

**Outputs:**
- JSONL traces: `plan_id → step_id → tool_call → result`
- Metrics: latency, success_rate, tokens, cost, errors
- Exporters: stdout, file, Prometheus, OTLP (Jaeger, Zipkin)
- Semantic conventions: `gen_ai.agent.name`, `gen_ai.operation.name`

---

### 8. MCP Auto-Discovery (`automation_core/mcp_auto.py`)

- Scans `mcp_servers/` for `*_mcp.py` + `manifest.yaml`
- Starts servers on-demand (stdio/HTTP)
- Health checks (`/health` endpoint)
- OAuth flow handling (Google Drive, GitHub)
- Auto-generates Kilo Code config

---

## 🖥️ MCP Servers (10 servers)

Each server in `mcp_servers/<name>/` with `manifest.yaml`:

| Server | Capabilities |
|--------|--------------|
| `context7_mcp` | `resolve_library_id`, `query_docs` |
| `sequential_thinking_mcp` | `think_step_by_step` |
| `filesystem_ripgrep_mcp` | `glob_search`, `ripgrep_search`, `file_read` |
| `git_github_mcp` | `gh_issue`, `gh_pr`, `gh_repo`, `gh_action`, `gh_release` |
| `playwright_mcp` | `browser_navigate`, `click`, `type`, `screenshot`, `live_view` |
| `search_mcp` | `search` (Brave/Tavily/Exa/DDG) |
| `database_mcp` | `db_query`, `db_schema`, `db_transaction` |
| `vector_mcp` | `vector_upsert`, `vector_search`, `vector_delete` |
| `memory_kg_mcp` | `memory_add`, `memory_search`, `kg_entity`, `kg_relation` |
| `google_drive_mcp` | `gdrive_list`, `read`, `write`, `search`, `upload`, `mkdir` |
| `unified_fs_mcp` | `fs_list`, `read`, `write`, `stat`, `search` (gdrive://, s3://, file://) |

**To use:** Add to `~/.config/kilo/mcp_servers.json` (auto-generated by `mcp_auto.py`)

---

## 🌐 Visual Browser (`browser/visual_browser.py` + `browser_cli.py`)

**Agent-friendly "see and act" interface:**

```python
browser = VisualBrowser()
await browser.navigate("https://github.com")
state = await browser.see()  # screenshot + element map
elements = await browser.find_elements("login button")
await browser.click_element(elements[0].element_id)
await browser.save_session("my_session")
```

**CLI:**
```bash
python browser_cli.py navigate https://example.com
python browser_cli.py see --url https://github.com --save /tmp/shot.png
python browser_cli.py find "login button" --url https://example.com
python browser_cli.py click elem_0 --url https://example.com
python browser_cli.py screenshot --url https://example.com
```

---

## ⚠️ Known Issues

### 1. Auto-initialize Bug in `achieve()`
**Symptom:** `automation.achieve()` returns `success=False, steps=0` even though tools execute successfully.

**Root cause:** `_initialized` flag race condition or registry not ready when planner runs.

**Workaround (ALWAYS DO THIS):**
```python
automation = KiloSwarmAutomation()
await automation.initialize()  # MANUAL INIT REQUIRED
result = await automation.achieve("your goal")  # Then works perfectly
```

### 2. MCP Server OAuth
Google Drive, GitHub need credentials in env:
```bash
export GOOGLE_DRIVE_CREDENTIALS_JSON="/path/to/creds.json"
export GITHUB_TOKEN="ghp_xxx"
export BRAVE_API_KEY="xxx"
export TAVILY_API_KEY="xxx"
```

### 3. Playwright Installation
```bash
pip install playwright && playwright install chromium
```

---

## 📦 Dependencies

**Core (required):**
```bash
pip install sentence-transformers rank-bm25 transformers tiktoken \
  datasketch toml cryptography dnspython aiodns httpx pyyaml \
  redis apscheduler litellm safetensors numpy scipy
```

**Optional (per feature):**
```bash
# RAG/ML
pip install faiss-cpu hnswlib docling marker-pdf colpali-engine

# Security
pip install presidio-analyzer presidio-anonymizer pycose sigstore cosign

# Browser
pip install playwright && playwright install chromium

# Monitoring
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp prometheus-client
```

---

## 🚀 Quick Start

```bash
cd /mnt/DATA/sendiri/Making-Ai/AI-swarm

# 1. Install deps
pip install -r requirements.txt  # or manual list above

# 2. Test visual browser
python browser_cli.py navigate https://example.com
python browser_cli.py see --url https://github.com --save /tmp/shot.png

# 3. Test automation
python3 -c "
import asyncio
from automation_core.automation import KiloSwarmAutomation

async def main():
    auto = KiloSwarmAutomation()
    await auto.initialize()  # REQUIRED!
    result = await auto.achieve('create a file /tmp/test.txt with content: hello')
    print(f'Success: {result.success}')
    await auto.shutdown()

asyncio.run(main())
"
```

---

## 🔧 Extending the System

### Add New MCP Server
1. Create `mcp_servers/my_server/` with `manifest.yaml` + `my_server.py`
2. Implement `MCPServer` subclass
3. Run `python -m automation_core.mcp_auto` to register

### Add New Reasoning Engine
1. Create `reasoning/my_engine.py` extending `ReasoningEngine`
2. Register in `reasoning/__init__.py`
3. Use `strategy=PlanningStrategy.MY_ENGINE` in planner

### Add New Tool
1. Add to `swarm_mcp.py` TOOLS dict
2. Or create MCP server
3. Auto-discovered by registry

---

## 📊 Project Stats

| Metric | Count |
|--------|-------|
| Python modules | 25 |
| Python files | ~230 |
| Lines of code | ~150,000+ |
| MCP servers | 10 |
| Reasoning engines | 17 |
| Sub-agent sessions used | 30+ parallel |

---

## 🎯 Next Steps for Continuation

1. **Fix auto-initialize bug** in `automation.py` `achieve()` method
2. **Add MCP server config generator** CLI command
3. **Implement visual grounding** (Florence-2/OmniParser) in `browser/visual_grounding.py`
4. **Add more skills** to `.kilo/skill/`
5. **Integrate with Kilo Code** via MCP config
6. **Add CI/CD pipeline** for automated testing

---

*This system was built using 30+ parallel sub-agents over multiple waves. Each module is independently testable and follows the "tool registry + planner + executor + memory" pattern.*
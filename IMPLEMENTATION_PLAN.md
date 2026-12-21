# kilo-swarm N-AI v8 — Master Implementation Plan

**Version:** 8.0  
**Date:** 2026-12-16  
**Status:** Phase 1 Planning Complete — Ready for Execution  
**Total Scope:** 15 Phases, 150+ Components, ~500+ Files Estimated

---

## 🎯 Vision
Transform kilo-swarm into a **production-grade, self-improving AI agent platform** with:
- Full MCP server ecosystem (20+ servers)
- Advanced agentic reasoning (CoT, ToT, ReAct, GoT, Reflexion)
- Enterprise RAG with GraphRAG, Agentic RAG, CRAG
- Multi-agent orchestration (Swarm, Hierarchical, MoA, LangGraph-style)
- Inference optimization (vLLM/SGLang, Speculative Decoding, Quantization)
- Fine-tuning pipeline (LoRA, DPO, GRPO, RLHF)
- Observability, Guardrails, Security, Long-term Memory
- Edge/Browser deployment (WebGPU, NPU, Federated)

---

## 📋 Phase Breakdown

### Phase 1: MCP Server Framework & Infrastructure (Foundation)
**Priority:** CRITICAL | **Duration:** 3-5 days | **Files:** ~30

| Component | Description | Dependencies |
|-----------|-------------|--------------|
| `mcp_server_base.py` | Abstract base class for all MCP servers | swarm_mcp.py |
| `mcp_registry.py` | Server discovery, health checks, load balancing | — |
| `context7_mcp.py` | Context7 docs lookup (already partially integrated) | Context7 API |
| `sequential_thinking_mcp.py` | Step-by-step reasoning tool | — |
| `git_github_mcp.py` | Git/GitHub/GitLab operations | GitHub CLI / API |
| `filesystem_ripgrep_mcp.py` | Fast file search + ripgrep | ripgrep binary |
| `playwright_mcp.py` | Browser automation (Playwright) | Playwright + browsers |
| `browserbase_firecrawl_mcp.py` | Cloud browser / web scraping | Browserbase / Firecrawl API |
| `search_mcp.py` | Unified search (Brave, Tavily, Exa) | API keys |
| `database_mcp.py` | PostgreSQL, MySQL, SQLite, Supabase | psycopg, pymysql, supabase-py |
| `vector_mcp.py` | MongoDB, Redis, Qdrant vector ops | pymongo, redis, qdrant-client |
| `memory_kg_mcp.py` | Memory + Knowledge Graph (Graphiti/Zep) | graphiti-core, zep-python |
| `docker_k8s_mcp.py` | Container orchestration | docker-py, kubernetes-py |
| `cloud_mcp.py` | AWS, Cloudflare, Vercel deployments | boto3, cloudflare, vercel |
| `observability_mcp.py` | Sentry, Datadog, Grafana integration | sentry-sdk, datadog, grafana-api |
| `collab_mcp.py` | Slack, Discord, Notion, Linear, Jira | slack-sdk, discord.py, notion-client |
| `figma_mcp.py` | Figma design token / component sync | figma-py |
| `lsp_mcp.py` | Language Server Protocol (code intel) | python-lsp-server, jedi |
| `e2b_sandbox_mcp.py` | Secure code execution sandbox | e2b-code-interpreter |
| `obsidian_gdrive_mcp.py` | Knowledge base sync | obsidian-api, google-drive-api |
| `security_mcp.py` | Semgrep, Snyk security scanning | semgrep, snyk |

**Deliverables:**
- `mcp_servers/` directory with 20+ server implementations
- `mcp_gateway.py` — unified MCP gateway with routing, auth, rate-limiting
- `mcp_config.yaml` — declarative server configuration
- Updated `swarm_mcp.py` to load external MCP servers dynamically

---

### Phase 2: Agentic Skills & Custom Rules System
**Priority:** CRITICAL | **Duration:** 3-4 days | **Files:** ~25

| Component | Description |
|-----------|-------------|
| `skill_registry.py` | Dynamic skill loading, versioning, dependencies |
| `plan_act_separator.py` | Architect (planner) ↔ Executor separation |
| `tdd_loop.py` | Test-Driven Development automation (Red-Green-Refactor) |
| `self_correction.py` | Reflection loop with critique → fix → verify |
| `diff_editor.py` | AST-aware diff-only editing (unified diff + search/replace) |
| `ast_repomap.py` | Repository map generation via tree-sitter |
| `lint_gate.py` | Auto-linting + type-checking (ruff, mypy, pyright) |
| `terminal_capture.py` | Terminal output/error log auto-capture & analysis |
| `hitl_checkpoints.py` | Human-in-the-loop approval gates |
| `task_decomposer.py` | Hierarchical task breakdown → sub-task checklists |
| `context_pruner.py` | Auto-summarization + context window management |
| `guardrails.py` | Scope-lock, dependency verification, atomic commits |
| `memory_bank.py` | Persistent project state (.clinerules, AGENTS.md, MEMORY.md) |
| `skill_templates/` | Templates for creating new skills quickly |

**Integration Points:**
- Extends `.kilo/skill/` structure
- Hooks into `swarm_mcp.py` tool execution
- Compatible with existing `000-swarm-core` policy

---

### Phase 3: Reasoning Frameworks
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~30

| Framework | Implementation | Use Case |
|-----------|---------------|----------|
| `cot_engine.py` | Chain-of-Thought with explicit trace | General reasoning |
| `zero_shot_cot.py` | "Let's think step by step" auto-injection | Zero-shot tasks |
| `auto_cot.py` | Automatic CoT example generation | Few-shot bootstrapping |
| `tot_engine.py` | Tree-of-Thoughts with backtracking | Complex planning |
| `got_engine.py` | Graph-of-Thoughts (DAG reasoning) | Multi-path reasoning |
| `sot_engine.py` | Skeleton-of-Thought (parallel + merge) | Long-form generation |
| `react_engine.py` | ReAct (Reason + Act loop) | Tool-use agents |
| `reflexion.py` | Reflexion + Self-Refine (verbal feedback) | Iterative improvement |
| `step_back.py` | Step-Back Prompting (abstraction) | Hard reasoning |
| `cove.py` | Chain-of-Verification (self-check) | Fact verification |
| `cod.py` | Chain-of-Density (iterative summarization) | Summarization |
| `least_to_most.py` | Least-to-Most (subproblem decomposition) | Math/Logic |
| `structured_output.py` | JSON Schema / Pydantic / Outlines / XGrammar | Constrained generation |
| `persona_framing.py` | Role/Persona + Negative Constraints | Specialized agents |
| `context_anchoring.py` | Anti Lost-in-the-Middle (position-aware) | Long context |
| `meta_prompting.py` | DSPy / TextGrad style optimization | Prompt tuning |
| `contrastive_decoding.py` | Self-Consistency + Majority Voting | Robust answers |

**Core Abstraction:** `ReasoningEngine` base class with pluggable strategies

---

### Phase 4: RAG & Context Engineering
**Priority:** HIGH | **Duration:** 5-7 days | **Files:** ~40

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| `hybrid_search.py` | Dense (BGE/ColBERT) + Sparse (BM25) fusion | sentence-transformers, rank-bm25 |
| `cross_encoder_rerank.py` | BGE-Reranker / Cohere Rerank / ColBERT | FlagEmbedding, cohere |
| `ast_chunker.py` | Semantic + AST-aware code chunking | tree-sitter, ast |
| `parent_document.py` | Parent-Document + Small-to-Big retrieval | langchain-style |
| `hyde.py` | Hypothetical Document Embeddings | LLM-generated docs |
| `multi_query.py` | Query expansion + decomposition | LLM rewrite |
| `graphrag.py` | Knowledge Graph + Vector retrieval | Graphiti, Neo4j |
| `agentic_rag.py` | Self-RAG / CRAG (Corrective RAG) | ReAct + RAG |
| `contextual_retrieval.py` | Anthropic-style contextual embeddings | — |
| `late_chunking.py` | Late chunking for long docs | — |
| `metadata_filter.py` | Time-decay, metadata filtering | — |
| `context_compression.py` | LLMLingua / selective context | llmlingua |
| `prompt_cache.py` | Prefix caching + prompt caching | Redis, vLLM |
| `rag_pipeline.py` | Unified RAG orchestration | — |

**Vector Stores Supported:** Qdrant, Pinecone, Weaviate, Chroma, PGVector, Redis, Milvus

---

### Phase 5: Multi-Agent Orchestration
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~30

| Pattern | Implementation | Description |
|---------|---------------|-------------|
| `model_router.py` | Semantic + Complexity-based routing | Small→Large fallback |
| `cascade_router.py` | Cascade routing with confidence thresholds | Cost optimization |
| `map_reduce.py` | Map-Reduce parallel workers | Batch processing |
| `adversarial_debate.py` | Generator-Critic / Adversarial debate | Quality improvement |
| `ensemble_voting.py` | Blind ensemble + LLM-as-Judge | Consensus |
| `hierarchical_supervisor.py` | Supervisor-Worker (LangGraph-style) | Complex workflows |
| `swarm_handoff.py` | Decentralized swarm with handoffs | Parallel agents |
| `pal_executor.py` | Program-Aided Language (Code Interpreter) | Math/Logic |
| `moa.py` | Mixture-of-Agents (layered) | Ensemble quality |
| `state_machine.py` | Cyclic graph workflow (LangGraph) | Stateful agents |
| `speculative_exec.py` | Parallel tool pre-fetching | Latency reduction |
| `orchestrator.py` | Unified multi-agent coordinator | — |

**State Management:** Persistent checkpoints, human-in-the-loop, rollback

---

### Phase 6: Inference Engine & Decoding Optimization
**Priority:** MEDIUM | **Duration:** 5-7 days | **Files:** ~35

| Optimization | Implementation | Backend |
|--------------|---------------|---------|
| `dynamic_sampling.py` | Temperature/Top-P/Min-P scaling | — |
| `speculative_decoding.py` | Medusa / EAGLE heads | vLLM, SGLang |
| `flash_attention.py` | FlashAttention-2/3 integration | xFormers, FlashAttn |
| `paged_attention.py` | PagedAttention + Continuous Batching | vLLM, SGLang |
| `kv_cache_quant.py` | FP8/Q8_0/Q4_0 KV quantization | vLLM |
| `weight_quant.py` | AWQ/GPTQ/EXL2/GGUF quantization | AutoAWQ, AutoGPTQ, llama.cpp |
| `activation_quant.py` | FP8/INT8 activation quantization | — |
| `disaggregated.py` | Prefill/Decode disaggregation | vLLM |
| `constrained_decoding.py` | GBNF/Regex/CFG grammar | Outlines, Guidance |
| `penalty_tuning.py` | Repetition/Frequency/Presence penalties | — |
| `thinking_budget.py` | Reasoning effort scaling (low/med/high) | OpenAI/o1 style |
| `yarn_rope.py` | YaRN/RoPE long-context extension | — |
| `tensor_parallel.py` | Tensor + Pipeline parallelism | Megatron, vLLM |
| `inference_gateway.py` | Unified inference API | — |

---

### Phase 7: Fine-Tuning & Alignment
**Priority:** MEDIUM | **Duration:** 5-7 days | **Files:** ~30

| Method | Implementation | Framework |
|--------|---------------|-----------|
| `sft_trainer.py` | Supervised Fine-Tuning | TRL, Axolotl |
| `lora_trainer.py` | LoRA / QLoRA / DoRA | PEFT, bitsandbytes |
| `dpo_trainer.py` | Direct Preference Optimization | TRL |
| `grpo_trainer.py` | Group Relative Policy Optimization | Custom |
| `orpo_trainer.py` | Odds Ratio Preference Optimization | Custom |
| `kto_trainer.py` | Kahneman-Tversky Optimization | Custom |
| `rlhf_trainer.py` | RLHF / RLAIF | TRL, OpenRLHF |
| `prm_orm.py` | Process vs Outcome Reward Models | Custom |
| `synthetic_data.py` | Rejection sampling + synthetic gen | — |
| `distillation.py` | Knowledge Distillation (Teacher→Student) | — |
| `model_merging.py` | SLERP / TIES / DARE merging | mergekit |
| `training_pipeline.py` | Unified training orchestrator | — |

**Tracking:** Weights & Biases, MLflow, TensorBoard integration

---

### Phase 8: Evaluation, Guardrails & Observability
**Priority:** MEDIUM | **Duration:** 4-5 days | **Files:** ~25

| Component | Description |
|-----------|-------------|
| `auto_evals.py` | Golden dataset regression testing |
| `llm_judge.py` | LLM-as-a-Judge + Pairwise rubric |
| `code_sandbox.py` | Deterministic code execution (E2B, Docker) |
| `guardrails.py` | NeMo Guardrails / Llama Guard integration |
| `hallucination_check.py` | Groundedness verification (RAGAS, TruLens) |
| `semantic_cache.py` | GPTCache / Redis semantic caching |
| `telemetry.py` | Token, latency, cost tracing (OpenTelemetry) |
| `ab_testing.py` | A/B prompt & model shadow testing |
| `eval_harness.py` | Unified evaluation runner | 

---

### Phase 9: Test-Time Compute & Inference Scaling
**Priority:** MEDIUM | **Duration:** 3-4 days | **Files:** ~20

| Technique | Implementation |
|-----------|---------------|
| `best_of_n.py` | Best-of-N sampling with verifier |
| `mcts.py` | Monte Carlo Tree Search for LLM reasoning |
| `beam_search_prm.py` | Beam Search + Process Reward Model |
| `verifier_guided.py` | Verifier-guided search + step-level pruning |
| `recursive_refine.py` | Recursive self-improvement / iterative refinement |
| `adaptive_compute.py` | Dynamic compute allocation (adaptive thinking time) |
| `weighted_voting.py` | Majority voting with weighted confidence |

---

### Phase 10: Long-Term Memory & State Management
**Priority:** MEDIUM | **Duration:** 4-5 days | **Files:** ~25

| Memory Type | Implementation |
|-------------|---------------|
| `episodic_memory.py` | Interaction history + event timeline |
| `semantic_memory.py` | Structured facts + knowledge base |
| `procedural_memory.py` | Learned skills + execution patterns |
| `memgpt_manager.py` | MemGPT/Letta virtual context management |
| `zep_mem0.py` | Zep / Mem0 automated extraction |
| `temporal_kg.py` | Graphiti temporal knowledge graphs |
| `memory_decay.py` | Decay, deduplication, conflict resolution |
| `scratchpad.py` | Cross-session state checkpointing |

---

### Phase 11: Multimodal, Vision & Audio
**Priority:** MEDIUM | **Duration:** 4-5 days | **Files:** ~25

| Capability | Implementation |
|------------|---------------|
| `som_prompting.py` | Set-of-Mark visual prompting (bbox + numbering) |
| `grounding_roi.py` | Grounding + Region-of-Interest cropping |
| `ocr_layout.py` | OCR + Layout-aware parsing (Docling, Marker) |
| `video_keyframe.py` | Video keyframe sampling + temporal compression |
| `multimodal_embed.py` | ColPali / ColQwen native embeddings |
| `speech_streaming.py` | Speech-to-Speech low-latency (WebRTC) |
| `vad_bargein.py` | VAD + Barge-in interruption handling |
| `audio_diarization.py` | Diarization + emotion/prosody conditioning |

---

### Phase 12: Tool Use, Function Calling & Computer Use
**Priority:** MEDIUM | **Duration:** 4-5 days | **Files:** ~25

| Capability | Implementation |
|------------|---------------|
| `parallel_tools.py` | Parallel + batch tool execution |
| `code_act.py` | Code-Act (Python for multi-tool orchestration) |
| `tool_rag.py` | Dynamic tool discovery + semantic retrieval |
| `tool_minification.py` | Schema minification + token compression |
| `idempotency.py` | Idempotency keys + dry-run simulation |
| `gui_grounding.py` | Screen parsing + mouse/keyboard actions |
| `accessibility_tree.py` | DOM / UI Automation tree parsing |
| `auto_retry.py` | Exponential backoff + error parsing |

---

### Phase 13: AI Security, Sandboxing & Red-Teaming
**Priority:** MEDIUM | **Duration:** 4-5 days | **Files:** ~25

| Capability | Implementation |
|------------|---------------|
| `microvm_sandbox.py` | Firecracker / gVisor / E2B / bubblewrap |
| `prompt_injection.py` | Injection/jailbreak detection classifiers |
| `dual_llm.py` | Dual-LLM quarantine (privileged vs quarantined) |
| `privilege_separation.py` | Least-privilege tool permissions |
| `pii_redaction.py` | PII masking + redaction |
| `watermarking.py` | Output watermarking + provenance |
| `canary_tokens.py` | System prompt leakage prevention |
| `red_teaming.py` | Automated adversarial fuzzing |

---

### Phase 14: Data Engineering & Context Hygiene
**Priority:** LOW | **Duration:** 3-4 days | **Files:** ~20

| Capability | Implementation |
|------------|---------------|
| `token_efficient.py` | TOML/YAML/Markdown table formatting |
| `minification.py` | Symbol/whitespace minification |
| `deduplication.py` | MinHash/LSH deduplication |
| `decontamination.py` | Benchmark leakage cleaning |
| `curriculum.py` | Curriculum learning (easy→hard) |
| `chat_template.py` | Model-specific chat templates |
| `tokenizer_expansion.py` | Multimodal/code-aware vocab expansion |
| `counterfactual.py` | Synthetic edge-case augmentation |

---

### Phase 15: Edge, Browser & Distributed Mesh AI
**Priority:** LOW | **Duration:** 4-5 days | **Files:** ~20

| Capability | Implementation |
|------------|---------------|
| `webgpu_inference.py` | Transformers.js / WebLLM WebGPU/WASM |
| `npu_providers.py` | ONNX Runtime / OpenVINO / CoreML NPU |
| `split_computing.py` | Edge-Cloud collaborative inference |
| `federated_lora.py` | Federated fine-tuning + LoRA hot-swap |
| `api_gateway.py` | LiteLLM / OpenRouter multi-provider gateway |
| `zdr_routing.py` | Zero-Data-Retention enforcement |

---

## 🔗 Cross-Cutting Concerns

### Configuration Management
- `config/` — YAML/TOML configs for all phases
- `config/schema.py` — Pydantic schemas for validation
- Environment variable overrides for all settings

### Testing Strategy
- Unit tests per component (`tests/unit/`)
- Integration tests (`tests/integration/`)
- E2E workflow tests (`tests/e2e/`)
- Golden dataset regression (`tests/golden/`)
- Property-based testing (Hypothesis)
- Chaos engineering for orchestration

### Documentation
- `docs/architecture/` — System design docs
- `docs/api/` — Auto-generated API reference
- `docs/guides/` — Usage guides per phase
- `docs/examples/` — Runnable examples

### CI/CD
- GitHub Actions for lint, test, build
- Docker images for each MCP server
- Helm charts for Kubernetes deployment
- Automated benchmarking on merge

---

## 🚀 Execution Order (Critical Path)

```
Phase 1 (MCP Framework) 
    → Phase 2 (Agentic Skills) 
    → Phase 3 (Reasoning) 
    → Phase 4 (RAG) 
    → Phase 5 (Multi-Agent)
    → Phase 6 (Inference) ← Parallel with 7,8
    → Phase 7 (Fine-tuning)
    → Phase 8 (Eval/Guardrails)
    → Phase 9 (Test-Time Compute)
    → Phase 10 (Memory)
    → Phase 11 (Multimodal)
    → Phase 12 (Tool Use)
    → Phase 13 (Security)
    → Phase 14 (Data)
    → Phase 15 (Edge)
```

**Parallel Tracks After Phase 5:**
- Track A: Inference (6) → Fine-tuning (7)
- Track B: Eval (8) → Test-Time (9) → Memory (10)
- Track C: Multimodal (11) → Tool Use (12) → Security (13)
- Track D: Data (14) → Edge (15)

---

## 📦 Repository Structure (Target)

```
kilo-swarm/
├── .kilo/
│   ├── skill/
│   │   ├── ai-3d-pipeline/          # Existing
│   │   ├── mcp-servers/             # NEW: 20+ MCP servers
│   │   ├── agentic-skills/          # NEW: Phase 2
│   │   ├── reasoning/               # NEW: Phase 3
│   │   ├── rag/                     # NEW: Phase 4
│   │   ├── orchestration/           # NEW: Phase 5
│   │   ├── inference/               # NEW: Phase 6
│   │   ├── training/                # NEW: Phase 7
│   │   ├── evaluation/              # NEW: Phase 8
│   │   ├── test_time_compute/       # NEW: Phase 9
│   │   ├── memory/                  # NEW: Phase 10
│   │   ├── multimodal/              # NEW: Phase 11
│   │   ├── tool_use/                # NEW: Phase 12
│   │   ├── security/                # NEW: Phase 13
│   │   ├── data_engineering/        # NEW: Phase 14
│   │   └── edge/                    # NEW: Phase 15
│   ├── mcp_gateway.py               # NEW: Unified MCP gateway
│   └── config.yaml                  # NEW: Master config
├── mcp_servers/                     # NEW: Standalone MCP servers
├── skills/                          # Existing skills
├── tests/
├── docs/
├── scripts/
├── swarm_mcp.py                     # Enhanced
├── swarm_extra_tools.py             # Enhanced
├── nvidia_key_router.py             # Existing
├── ai_3d_pipeline.py                # Existing
├── IMPLEMENTATION_PLAN.md           # THIS FILE
└── README.md
```

---

## ✅ Success Criteria per Phase

| Phase | Must-Have Deliverables |
|-------|------------------------|
| 1 | 20+ MCP servers working, gateway routing, health checks |
| 2 | Plan-Act separation, TDD loop, self-correction, memory bank |
| 3 | 10+ reasoning frameworks pluggable via common interface |
| 4 | Hybrid search + GraphRAG + Agentic RAG pipeline working |
| 5 | 5+ orchestration patterns, state persistence, human-in-loop |
| 6 | vLLM/SGLang integration, speculative decoding, quantization |
| 7 | LoRA/QLoRA/DPO/GRPO training pipelines with tracking |
| 8 | Automated evals, LLM judge, guardrails, telemetry dashboard |
| 9 | MCTS + Best-of-N + PRM beam search working |
| 10 | Episodic/Semantic/Procedural memory with MemGPT-style mgmt |
| 11 | SoM, OCR, Video, Speech streaming, Audio diarization |
| 12 | Parallel tools, Code-Act, GUI grounding, dynamic tool RAG |
| 13 | MicroVM sandbox, injection detection, dual-LLM, red-team |
| 14 | Token-efficient formats, deduplication, curriculum learning |
| 15 | WebGPU/WASM, NPU, Split computing, Federated LoRA, ZDR |

---

## 🎯 Immediate Next Steps (Phase 1)

1. **Create `mcp_servers/` directory structure**
2. **Implement `mcp_server_base.py`** — abstract base with stdio/HTTP transports
3. **Implement `mcp_registry.py`** — discovery, health, load balancing
4. **Port existing tools to MCP servers** (swarm_shell, swarm_git, etc.)
5. **Build `context7_mcp.py`** — complete integration
6. **Build `sequential_thinking_mcp.py`** — reasoning tool
7. **Build `filesystem_ripgrep_mcp.py`** — fast search
8. **Build `git_github_mcp.py`** — version control
9. **Build `playwright_mcp.py`** — browser automation
10. **Build `database_mcp.py`** — SQL + vector databases
11. **Create `mcp_gateway.py`** — unified entry point
12. **Update `swarm_mcp.py`** to load external MCP servers

---

## 📝 Notes

- **Backward Compatibility:** All existing functionality must continue working
- **Modularity:** Each phase is independently usable
- **Observability:** Every component emits structured logs + metrics
- **Security:** Sandbox by default, least privilege, audit trails
- **Performance:** Async-first, connection pooling, caching at every layer
- **Testing:** >80% coverage target, property-based + chaos testing

---

*This plan is a living document. Update as implementation progresses.*

---

## 🛡️ Phases 16-26: OS Control, Browser Automation, Autonomous Agents, Workflows, Protocols & Security

### Phase 16: OS-Level Control & Laptop Integration
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~30

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| `pty_shell.py` | Interactive PTY session control (async) | ptyprocess, asyncio |
| `daemon_manager.py` | Background daemon + long-running process mgmt | systemd, supervisord |
| `window_manager.py` | X11/Wayland/Win32/macOS focus control | python-xlib, pywinauto, Quartz |
| `clipboard_monitor.py` | Clipboard read/write + history | pyperclip, clipboard |
| `notifications.py` | Native OS notifications + system tray | notify2, pystray, rumps |
| `system_telemetry.py` | CPU/RAM/GPU/Battery/Thermal monitoring | psutil, gpustat, nvidia-ml-py |
| `fs_watcher.py` | inotify/fsevents/Watchdog file events | watchdog, pyinotify |
| `audio_io.py` | Audio I/O + wake-word (Porcupine/Picovoice) | pyaudio, pvporcupine |
| `keyboard_macros.py` | Shortcut/macro injection (ydotool/xdotool/pyautogui) | pyautogui, ydotool |
| `screen_capture.py` | Screen capture, region crop, video recording | mss, ffmpeg-python |
| `network_tunnels.py` | Local network, port forwarding, SSH tunnels | paramiko, sshtunnel |
| `dotfiles_env.py` | Dotfiles, env vars, systemd service mgmt | python-dotenv, systemd-python |

---

### Phase 17: Advanced Browser & Web Automation
**Priority:** HIGH | **Duration:** 5-6 days | **Files:** ~30

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| `browser_profiles.py` | Persistent headless/headful profile control | Playwright, Chrome DevTools Protocol |
| `cdp_injection.py` | CDP direct injection + runtime evaluation | chrome-remote-interface |
| `dom_distillation.py` | DOM + Accessibility tree anti-bloat parsing | accessibility-tree, lxml |
| `network_intercept.py` | Request interception, mocking, XHR/Fetch sniffing | Playwright CDP, mitmproxy |
| `storage_persistence.py` | Cookie/LocalStorage/Session state persistence | playwright, browser-use |
| `multi_tab_scraper.py` | Multi-tab/context parallel scraping | Playwright, asyncio |
| `visual_grounding.py` | OmniParser / Set-of-Mark clickable overlay | OmniParser, Florence-2 |
| `captcha_simulation.py` | Human-like behavioral simulation (mouse, timing) | playwright-stealth, curio |
| `auto_form_fill.py` | Auto form filling + file upload/download | Playwright, selenium |
| `extension_bridge.py` | Browser extension sidebar/page-context agent | WebExtensions, webext-bridge |

---

### Phase 18: Autonomous Agent Loops & Cognitive Features
**Priority:** HIGH | **Duration:** 5-7 days | **Files:** ~35

| Component | Description | Theory |
|-----------|-------------|--------|
| `ooda_loop.py` | Observe-Orient-Decide-Act execution cycle | Boyd's OODA |
| `htn_planner.py` | Hierarchical Task Network goal-conditioned planning | HTN, SHOP2 |
| `dynamic_replanner.py` | Self-healing error recovery + re-planning | ReAct + Reflection |
| `subagent_spawner.py` | Fork-join delegation + sub-agent management | Actor model |
| `async_task_queue.py` | Background queues + event-driven triggers | asyncio, celery, redis |
| `proactive_heartbeat.py` | Cron + condition-based autonomous execution | APScheduler |
| `curiosity_explorer.py` | Curiosity-driven exploration + env mapping | Intrinsic motivation |
| `skill_synthesis.py` | Agent writes & saves reusable scripts/tools | Code generation + persistence |
| `blackboard.py` | Shared blackboard / multi-agent message bus | Redis pub/sub, ZeroMQ |
| `confidence_escalation.py` | Risk-tiered HITL approval gates | Uncertainty quantification |

---

### Phase 19: Workflow Automation & App Integration
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~25

| Component | Description | Integration |
|-----------|-------------|-------------|
| `webhook_listener.py` | Event-driven pipelines (n8n/Activepieces/Temporal) | FastAPI, webhook |
| `local_ipc.py` | Unix sockets / named pipes / gRPC local IPC | grpc, unix-sockets |
| `office_automation.py` | LibreOffice/Pandoc/PyMuPDF document automation | libreoffice, pandoc, pymupdf |
| `email_calendar.py` | IMAP/SMTP/Matrix/Telegram auto-triage | imaplib, smtplib, matrix-nio |
| `git_worktree_iso.py` | Isolated agent worktrees (branch/folder separation) | gitpython, worktree |
| `ide_hooks.py` | VS Code/Neovim/Zed diagnostic & refactor API | LSP, DAP, vscode-api |
| `db_migration.py` | Database migration + seed automation | alembic, django-migrations |
| `ci_cd_orchestrator.py` | Automated CI/CD + Docker Compose orchestration | github-actions, docker-compose |

---

### Phase 20: Agent Protocols & Interoperability
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~20

| Protocol | Implementation | Spec |
|----------|---------------|------|
| `mcp_server.py` | Model Context Protocol (tools/resources/prompts) | MCP 2024-11-05 |
| `a2a_protocol.py` | Agent-to-Agent communication & discovery | A2A v1 |
| `acp_protocol.py` | Agent Communication Protocol + Agent Cards | ACP |
| `openai_swarm.py` | OpenAI Swarm / Responses API handoff | OpenAI Swarm |
| `otel_agents.py` | OpenTelemetry distributed spans for agents | OTEL semantic conventions |
| `wasi_sandbox.py` | WASI / MicroVM RPC sandboxed execution | wasmtime, wasmer |

---

### Phase 21: Endpoint, OS & Personal Data Protection
**Priority:** CRITICAL | **Duration:** 5-6 days | **Files:** ~30

| Protection | Implementation | Standard |
|------------|---------------|----------|
| `cow_workspace.py` | Ephemeral Copy-on-Write OverlayFS workspaces | overlayfs, fuse |
| `path_allowlist.py` | Strict allowlist + sensitive dir blacklist (~/.ssh, ~/.gnupg, ~/.aws) | — |
| `keyring_vault.py` | OS keyring integration (libsecret/GNOME/macOS/1Password) | keyring, secretstorage |
| `env_scrubber.py` | Env var scrubbing + ephemeral token injection | python-dotenv |
| `rootless_containers.py` | Rootless Podman/Docker/bubblewrap namespaces | podman, bubblewrap |
| `mac_profiles.py` | AppArmor/SELinux/macOS Seatbelt MAC profiles | apparmor, selinux |
| `readonly_rootfs.py` | Read-only root filesystem mounts | overlayfs |
| `egress_filter.py` | Outbound network filtering + domain allowlist | mitmproxy, eBPF, nftables |
| `clipboard_guard.py` | Auto-clear + sensitive paste blocking | pyperclip hooks |
| `screen_privacy.py` | Screenshot/screen-share masking (auto-blur) | mss, PIL, X11/Wayland |

---

### Phase 22: Prompt Injection, Context & Input Security
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

| Defense | Implementation | Reference |
|---------|---------------|-----------|
| `instruction_data_sep.py` | Delimiters, XML tagging, cryptographic boundaries | Anthropic, Microsoft |
| `spotlighting.py` | Datamarking for external/untrusted data | Google DeepMind |
| `injection_classifier.py` | Multi-layer classifiers (Lakera/Prompt Guard/DeBERTa) | transformers, onnx |
| `indirect_sanitizer.py` | Indirect injection sanitization (web/email/PDF/README) | — |
| `dual_llm_quarantine.py` | Privileged planner vs untrusted reader architecture | Simon Willison |
| `canary_tokens.py` | Exfiltration tripwires + canary injection | Honeytoken |
| `unicode_stripper.py` | Homoglyph/invisible char/Base64 payload stripping | unidecode, regex |
| `context_integrity.py` | Context window integrity hashing | Merkle tree |

---

### Phase 23: RAG, Vector DB & Long-Term Memory Security
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

| Security | Implementation | Standard |
|----------|---------------|----------|
| `rag_acl.py` | Document-level ACL + RBAC retrieval filtering | OPA, Casbin |
| `pii_scrubber.py` | Local PII/SPI NER before embedding (Presidio) | microsoft-presidio |
| `encrypted_vectors.py` | Encrypted vector storage + at-rest encryption | SQLCipher, LUKS, age |
| `inversion_defense.py` | Vector inversion + embedding reconstruction defense | — |
| `poisoning_detection.py` | Memory poisoning anomaly detection + quarantine | Isolation Forest |
| `tenant_isolation.py` | Cross-session tenant/project isolation | Row-level security |
| `ephemeral_index.py` | Zero-disk in-memory vector index for private docs | FAISS, HNSWlib |
| `provenance_signing.py` | Cryptographic provenance + source signing on KG | COSE, DSSE |

---

### Phase 24: Tool Execution, MCP & Code Sandboxing Security
**Priority:** CRITICAL | **Duration:** 5-6 days | **Files:** ~30

| Sandbox | Implementation | Tech |
|---------|---------------|------|
| `microvm_sandbox.py` | Firecracker/Kata/Cloud Hypervisor hardware isolation | firecracker, kata |
| `gvisor_wasi.py` | gVisor user-space kernel + WASI capability sandboxes | gvisor, wasmtime |
| `scoped_oauth.py` | Per-tool scoped OAuth + JIT short-lived credentials | OAuth2, Vault |
| `risk_tiering.py` | Read-only auto-approve vs Write/Delete/Network HITL | — |
| `dry_run_rollback.py` | Diff preview + mandatory rollback (ZFS/Btrfs/Git stash) | zfs, btrfs, git |
| `ast_parser.py` | Command AST parsing + shell metacharacter blocking | ast, shlex |
| `circuit_breaker.py` | Rate limiting, token budget, infinite-loop breakers | token-bucket |
| `mcp_signing.py` | Binary signing, hash pinning, rug-pull detection | cosign, sigstore |

---

### Phase 25: Inference, Model Privacy & Network Security
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

| Privacy | Implementation | Standard |
|---------|---------------|----------|
| `air_gapped.py` | Offline-only local inference switch | — |
| `zdr_enforcement.py` | Zero-Data-Retention + No-Training contract enforcement | — |
| `confidential_compute.py` | NVIDIA H100 TEE / Intel TDX / AMD SEV-SNP | nvidia-cc, intel-tdx |
| `mtls_agents.py` | mTLS + cert pinning for inter-agent comms | certifi, truststore |
| `dp_sgd.py` | Differential Privacy (DP-SGD) for personal fine-tuning | Opacus, TensorFlow Privacy |
| `safetensors_only.py` | SafeTensors enforcement — anti-pickle RCE | safetensors |
| `audit_logs.py` | Cryptographic audit trails (Merkle tree logs) | Trillian, merkle |
| `secret_scanner.py` | Gitleaks/TruffleHog scan on AI output before exec | gitleaks, trufflehog |

---

### Phase 26: AI Supply Chain, Governance & Compliance
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

| Governance | Implementation | Framework |
|------------|---------------|-----------|
| `ai_bom.py` | AI Bill of Materials + model lineage verification | SPDX, CycloneDX |
| `supply_chain_scan.py` | Static/dynamic scan on skills/plugins/MCP repos | Syft, Grype, Trivy |
| `red_teaming_auto.py` | Automated adversarial fuzzing (Garak/PyRIT) | garak, pyrit |
| `drift_detection.py` | Behavioral drift + misalignment anomaly detection | Evidently, WhyLabs |
| `kill_switch.py` | Instant process suspension hotkey + panic button | — |
| `compliance_map.py` | OWASP Top 10 LLM / NIST AI RMF / ISO 42001 mapping | — |

---

## 📦 Updated Repository Structure (Phases 16-26)

```
kilo-swarm/
├── .kilo/
│   ├── skill/
│   │   ├── ai-3d-pipeline/
│   │   ├── mcp-servers/
│   │   ├── agentic-skills/
│   │   ├── reasoning/
│   │   ├── rag/
│   │   ├── orchestration/
│   │   ├── inference/
│   │   ├── training/
│   │   ├── evaluation/
│   │   ├── test_time_compute/
│   │   ├── memory/
│   │   ├── multimodal/
│   │   ├── tool_use/
│   │   ├── security/
│   │   ├── data_engineering/
│   │   ├── edge/
│   │   ├── os_control/              # NEW: Phase 16
│   │   ├── browser_automation/      # NEW: Phase 17
│   │   ├── autonomous/              # NEW: Phase 18
│   │   ├── workflows/               # NEW: Phase 19
│   │   ├── protocols/               # NEW: Phase 20
│   │   ├── endpoint_security/       # NEW: Phase 21
│   │   ├── injection_security/      # NEW: Phase 22
│   │   ├── rag_security/            # NEW: Phase 23
│   │   ├── sandbox_security/        # NEW: Phase 24
│   │   ├── inference_security/      # NEW: Phase 25
│   │   └── governance/              # NEW: Phase 26
│   ├── mcp_gateway.py
│   └── config.yaml
├── mcp_servers/
├── skills/
├── tests/
├── docs/
├── scripts/
├── swarm_mcp.py
├── swarm_extra_tools.py
├── nvidia_key_router.py
├── ai_3d_pipeline.py
├── IMPLEMENTATION_PLAN.md
└── README.md
```

---

## 🚀 Updated Execution Order (Critical Path with Security)

```
Phase 1 (MCP Framework) 
    → Phase 2 (Agentic Skills) 
    → Phase 3 (Reasoning) 
    → Phase 4 (RAG) 
    → Phase 5 (Multi-Agent)
    → Phase 20 (Protocols)           ← NEW: Foundation for interop
    → Phase 21 (Endpoint Security)   ← NEW: Secure foundation FIRST
    → Phase 22 (Injection Security)  ← NEW: Input protection
    → Phase 6 (Inference) ← Parallel with 7,8,23,24,25
    → Phase 7 (Fine-tuning)
    → Phase 8 (Eval/Guardrails)
    → Phase 9 (Test-Time Compute)
    → Phase 10 (Memory)
    → Phase 11 (Multimodal)
    → Phase 12 (Tool Use)
    → Phase 13 (Security)
    → Phase 23 (RAG Security)        ← NEW: Memory protection
    → Phase 24 (Sandbox Security)    ← NEW: Execution protection
    → Phase 25 (Inference Security)  ← NEW: Model protection
    → Phase 16 (OS Control)          ← NEW: Laptop integration
    → Phase 17 (Browser Automation)  ← NEW: Web integration
    → Phase 18 (Autonomous Loops)    ← NEW: Cognitive core
    → Phase 19 (Workflows)           ← NEW: App integration
    → Phase 26 (Governance)          ← NEW: Compliance
    → Phase 14 (Data)
    → Phase 15 (Edge)
```

**Security-First Parallel Tracks After Phase 5:**
- Track A: Protocols (20) → Endpoint Security (21) → Injection Security (22)
- Track B: Inference (6) → Fine-tuning (7) → Inference Security (25)
- Track C: Eval (8) → Test-Time (9) → Memory (10) → RAG Security (23)
- Track D: Multimodal (11) → Tool Use (12) → Sandbox Security (24)
- Track E: OS Control (16) → Browser (17) → Autonomous (18) → Workflows (19) → Governance (26)

---

## ✅ Updated Success Criteria (Phases 16-26)

| Phase | Must-Have Deliverables |
|-------|------------------------|
| 16 | PTY shell, daemon mgmt, window focus, clipboard, notifications, telemetry, fs watch, audio, macros, screen capture, SSH tunnels, dotfiles |
| 17 | Persistent profiles, CDP injection, DOM distillation, network intercept, storage persistence, multi-tab, visual grounding, CAPTCHA sim, form fill, extension bridge |
| 18 | OODA loop, HTN planner, dynamic replan, sub-agent fork-join, async queues, proactive heartbeat, curiosity explorer, skill synthesis, blackboard, confidence escalation |
| 19 | Webhook listeners, local IPC, office automation, email/calendar triage, git worktree isolation, IDE hooks, DB migration, CI/CD orchestration |
| 20 | MCP server, A2A protocol, ACP + Agent Cards, OpenAI Swarm handoff, OTEL spans, WASI sandbox |
| 21 | CoW workspaces, path allowlist/blacklist, OS keyring, env scrubbing, rootless containers, MAC profiles, readonly rootfs, egress filtering, clipboard guard, screen privacy |
| 22 | Instruction-data separation, spotlighting/datamarking, multi-layer classifiers, indirect sanitization, dual-LLM quarantine, canary tokens, unicode stripping, context integrity hashing |
| 23 | Document ACL + RBAC, Presidio PII scrubbing, encrypted vectors + at-rest, inversion defense, poisoning detection, tenant isolation, ephemeral in-memory index, provenance signing |
| 24 | Firecracker/Kata microVMs, gVisor + WASI, per-tool scoped OAuth + JIT, risk tiering + HITL, dry-run + rollback (ZFS/Btrfs/Git), AST parsing + metachar blocking, circuit breakers, MCP binary signing + hash pinning |
| 25 | Air-gapped mode, ZDR enforcement, confidential compute (TEE/TDX/SEV), mTLS + cert pinning, DP-SGD, SafeTensors-only, Merkle audit logs, secret scanning on output |
| 26 | AI-BOM + lineage, supply chain scanning, automated red-teaming (Garak/PyRIT), drift detection, kill-switch, OWASP/NIST/ISO compliance mapping |

---

## 📝 Notes (Updated)

- **Security-First:** Phases 21-25 are CRITICAL priority — implement BEFORE exposing agents to production
- **Backward Compatibility:** All existing functionality must continue working
- **Modularity:** Each phase is independently usable
- **Observability:** Every component emits structured logs + metrics
- **Security:** Sandbox by default, least privilege, audit trails
- **Performance:** Async-first, connection pooling, caching at every layer
- **Testing:** >80% coverage target, property-based + chaos testing
- **Compliance:** Map to OWASP Top 10 for LLM, NIST AI RMF, ISO/IEC 42001

---

*This plan is a living document. Update as implementation progresses.*

---

## 🐧 Phases 27-32: Fedora-Specific MAC, Btrfs, Wayland, Network, GPU & Secrets Hardening

*These phases provide **production-ready Fedora Linux implementations** for the security foundations (Phases 21-26). They leverage Fedora's native tooling: SELinux, Btrfs, firewalld, Podman, RPM, PipeWire, Wayland, and systemd.*

---

### Phase 27: Fedora MAC & Kernel-Level Isolation
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Implements Mandatory Access Control and kernel-level sandboxing using Fedora's native SELinux, systemd, and LSM stack.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `selinux_policy.py` | Custom SELinux policy modules for AI agent processes (`audit2allow`, `semodule`) | `policycoreutils`, `selinux-policy-devel` |
| `selinux_sandbox.py` | SELinux sandbox transitions (`sandbox -X`, `sandbox_web_t`, `sandbox_net_t`) | `sandbox` command |
| `systemd_sandbox_units.py` | Ephemeral systemd units with hardening (`ProtectHome=tmpfs`, `ProtectSystem=strict`, `PrivateNetwork=yes`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`) | `systemd-run`, `systemd.exec` |
| `bubblewrap_wrapper.py` | Unprivileged namespace wrappers for MCP/CLI tools via `bwrap` | `bubblewrap`, `flatpak` |
| `seccomp_profiles.py` | Seccomp-BPF syscall filter profiles for AI code execution | `libseccomp`, `seccomp` |
| `fapolicyd_rules.py` | File Access Policy Daemon whitelisting for AI binaries/scripts | `fapolicyd`, `fagenrules` |
| `landlock_sandbox.py` | Landlock LSM self-sandboxing for sub-processes (Linux 5.13+) | `python-landlock`, `landlock` |
| `systemd_slices.py` | Resource control slices (`CPUQuota=`, `MemoryMax=`, `IOWeight=`) to prevent system freeze | `systemd.resource-control` |

**Key Files:**
- `/etc/selinux/policy/modules/ai-agent.te` — Custom policy source
- `/etc/systemd/system/ai-agent@.service` — Template unit
- `/etc/fapolicyd/rules.d/10-ai-agent.rules` — Binary allowlist
- `/etc/systemd/system/ai-agent.slice` — Resource slice

---

### Phase 28: Fedora Btrfs, Storage & Snapshot Armor
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Leverages Fedora's default Btrfs filesystem for Copy-on-Write isolation, atomic snapshots, and instant cloning.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `btrfs_subvolumes.py` | CoW subvolume isolation (`@ai-workspace`, `@ai-models`, `@ai-cache`) | `btrfs-progs`, `subvolume` |
| `btrfs_snapshots.py` | Automated pre/post-agent snapshots via `snapper` + `btrfs subvolume snapshot -r` | `snapper`, `btrfs` |
| `reflink_cloning.py` | Instant `cp --reflink=always` for risk-free project modification trials | `coreutils` (reflink) |
| `fscrypt_encryption.py` | Per-directory encryption for sensitive data (`systemd-homed` or `fscrypt`) | `fscrypt`, `systemd-homed` |
| `overlayfs_workspace.py` | OverlayFS lowerdir (read-only) + upperdir (ephemeral) for agent workspace | `overlayfs`, `mount` |
| `immutable_dotfiles.py` | `chattr +i` on critical dotfiles (`~/.bashrc`, `~/.zshrc`, `~/.ssh/config`) | `chattr`, `lsattr` |
| `zram_tuning.py` | ZRAM + zstd compression + `systemd-oomd` for local model inference | `zram-generator`, `systemd-oomd` |
| `podman_quadlet.py` | Rootless Podman Quadlet (`~/.config/containers/systemd/`) with `--read-only` + `--security-opt label=type:container_runtime_t` | `podman`, `quadlet` |

**Key Files:**
- `/etc/snapper/configs/ai-workspace` — Snapper config
- `/etc/fscrypt.conf` — Encryption policy
- `~/.config/containers/systemd/ai-agent.container` — Quadlet unit
- `/etc/systemd/zram-generator.conf` — ZRAM config

---

### Phase 29: Fedora Wayland, PipeWire & Desktop Automation Security
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Secures GUI/Desktop automation on Fedora's Wayland + PipeWire stack using XDG Desktop Portals and nested compositors.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `xdg_portals.py` | XDG Desktop Portals (`xdg-desktop-portal-gnome/kde`) for granular ScreenCast & FileChooser permissions | `xdg-desktop-portal`, `portal` |
| `pipewire_virtual_audio.py` | PipeWire virtual sink/source routing for voice agents without system mic leakage | `pipewire`, `pw-cli`, `wireplumber` |
| `wayland_input_injection.py` | `ydotool`/`wtype`/`dotool` Wayland input injection with `uinput` group isolation | `ydotool`, `wtype`, `libinput` |
| `kwin_gnome_isolation.py` | GNOME/KWin D-Bus & window rules to prevent agent reading password manager windows | `gsettings`, `kwriteconfig` |
| `wl_clipboard_sanitizer.py` | `wl-clipboard` ephemeral copy/paste sanitization + auto-wipe timer | `wl-clipboard`, `wl-clipboard-history` |
| `nested_compositor.py` | Wayland sub-compositor (cage/gamescope/weston) for isolated GUI/browser agent sessions | `cage`, `gamescope`, `weston` |

**Key Files:**
- `~/.config/pipewire/wireplumber/ai-agent.lua` — WirePlumber rules
- `/etc/udev/rules.d/99-uinput.rules` — uinput group access
- `~/.config/cage/ai-agent.cfg` — Nested compositor config

---

### Phase 30: Fedora Network, Firewalld & Tunnel Hardening
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Network isolation using firewalld rich rules, network namespaces, eBPF, and split-tunneling.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `firewalld_ai_zone.py` | Dedicated `ai-sandbox` zone with default-drop egress + rich rules | `firewalld`, `firewall-cmd` |
| `netns_isolation.py` | Network namespace (`ip netns`) + veth pair for MCP/browser agent isolation | `iproute2`, `ip-netns` |
| `ebpf_monitoring.py` | eBPF packet filtering (`bpfilter`/`Cilium Tetragon`) for AI process outbound monitoring | `bcc`, `bpftrace`, `cilium` |
| `wireguard_split_tunnel.py` | WireGuard/ProtonVPN split-tunneling via cgroup (`nftables meta cgroup`) for AI traffic | `wireguard-tools`, `nftables` |
| `local_reverse_proxy.py` | Local reverse proxy + egress allowlist (`mitmproxy`/`Squid`/`Tinyproxy`) on 127.0.0.1 | `mitmproxy`, `squid` |
| `dns_sinkhole.py` | `systemd-resolved` DNS-over-TLS + sinkholing telemetry/exfiltration domains | `systemd-resolved`, `resolved.conf` |
| `ssh_tunnel_scoping.py` | SSH agent forwarding lockout + ephemeral `cloudflared`/`Tailscale` tunnel scoping | `cloudflared`, `tailscale` |

**Key Files:**
- `/etc/firewalld/zones/ai-sandbox.xml` — Custom zone
- `/etc/nftables/ai-sandbox.nft` — nftables rules
- `/etc/systemd/resolved.conf.d/ai-sinkhole.conf` — DNS sinkhole
- `~/.config/cloudflared/ai-tunnel.yml` — Tunnel config

---

### Phase 31: Fedora Hardware Acceleration, GPU/iGPU & Local Runtime Tuning
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~25

*Optimizes local inference on Fedora with ROCm/HIP (AMD), OpenVINO (Intel), NVIDIA CUDA, and dynamic power profiles.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `rocm_hip_vulkan.py` | ROCm/HIP + Vulkan (RADV Mesa) offloading for AMD Radeon iGPU/dGPU (`llama.cpp`, `Ollama`, `vLLM`) | `rocm`, `mesa-vulkan-drivers`, `hip` |
| `openvino_intel.py` | OpenVINO + Intel Level Zero/SYCL acceleration for Core Ultra/NPU | `openvino`, `intel-level-zero`, `oneapi` |
| `nvidia_cuda_podman.py` | RPM Fusion NVIDIA CUDA + Container Toolkit (`nvidia-ctk` CDI for rootless Podman) | `nvidia-driver`, `nvidia-container-toolkit` |
| `tuned_profiles.py` | `tuned`/`powerprofilesctl` dynamic switching (performance during inference, power-saver idle) | `tuned`, `power-profiles-daemon` |
| `scheduling_priority.py` | `gamemoderun`/`nice`/`ionice` priority to prevent UI lag during token generation | `gamemode`, `schedtool` |
| `oom_prevention.py` | `earlyoom`/`nohang` daemon to prevent kernel panic on VRAM/RAM exhaustion | `earlyoom`, `nohang` |
| `sysctl_tuning.py` | Kernel sysctl memory/shared memory tuning (`vm.swappiness`, `vm.vfs_cache_pressure`, `kernel.shmmax`) | `sysctl.d`, `procps-ng` |

**Key Files:**
- `/etc/tuned/ai-inference/tuned.conf` — Tuned profile
- `/etc/sysctl.d/99-ai-inference.conf` — Sysctl params
- `/etc/nvidia-container-runtime/config.toml` — NVIDIA CDI config
- `/etc/earlyoom.conf` — OOM prevention

---

### Phase 32: Fedora Identity, Secrets & Supply Chain Integrity
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Identity management, secret handling, and supply chain verification using Fedora's native tooling.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `gnome_keyring_secrets.py` | GNOME Keyring/KWallet `secret-tool` CLI retrieval for API keys (no `.env` hardcoding) | `libsecret`, `gnome-keyring`, `kwallet` |
| `pass_gpg_yubikey.py` | `pass` (Unix password manager) + GPG Smartcard/YubiKey touch confirmation for destructive actions | `pass`, `gnupg2`, `ykman` |
| `age_sops_config.py` | `age`/`sops` encrypted config files for multi-agent secrets | `age`, `sops` |
| `rpm_gpg_enforcement.py` | RPM GPG signature enforcement + DNF repo pinning (`repo_gpgcheck=1`) | `rpm`, `dnf`, `repo_gpgcheck` |
| `auditd_rules.py` | Linux Audit Daemon rules (`auditctl -w ~/.ssh -p rwxa -k ai_access`) for illegal agent access detection | `audit`, `auditctl`, `ausearch` |
| `aide_integrity.py` | AIDE (Advanced Intrusion Detection Environment) file integrity monitoring on host system | `aide`, `aide.conf` |
| `usbguard_policy.py` | USBGuard policy to block external hardware/storage access by agent processes | `usbguard`, `usbguard-daemon` |

**Key Files:**
- `~/.password-store/ai-agents/` — Pass entries
- `/etc/dnf/dnf.conf` — `repo_gpgcheck=1`
- `/etc/audit/rules.d/99-ai-agent.rules` — Audit rules
- `/etc/aide.conf` — AIDE config
- `/etc/usbguard/rules.d/99-ai-agent.rules` — USBGuard rules

---

## 📦 Updated Repository Structure (Phases 27-32)

```
kilo-swarm/
├── .kilo/
│   ├── skill/
│   │   ├── ai-3d-pipeline/
│   │   ├── mcp-servers/
│   │   ├── agentic-skills/
│   │   ├── reasoning/
│   │   ├── rag/
│   │   ├── orchestration/
│   │   ├── inference/
│   │   ├── training/
│   │   ├── evaluation/
│   │   ├── test_time_compute/
│   │   ├── memory/
│   │   ├── multimodal/
│   │   ├── tool_use/
│   │   ├── security/
│   │   ├── data_engineering/
│   │   ├── edge/
│   │   ├── os_control/
│   │   ├── browser_automation/
│   │   ├── autonomous/
│   │   ├── workflows/
│   │   ├── protocols/
│   │   ├── endpoint_security/
│   │   ├── injection_security/
│   │   ├── rag_security/
│   │   ├── sandbox_security/
│   │   ├── inference_security/
│   │   ├── governance/
│   │   ├── fedora_mac/              # NEW: Phase 27
│   │   ├── fedora_btrfs/            # NEW: Phase 28
│   │   ├── fedora_wayland/          # NEW: Phase 29
│   │   ├── fedora_network/          # NEW: Phase 30
│   │   ├── fedora_gpu/              # NEW: Phase 31
│   │   └── fedora_identity/         # NEW: Phase 32
│   ├── mcp_gateway.py
│   └── config.yaml
├── mcp_servers/
├── skills/
├── tests/
├── docs/
├── scripts/
├── fedora/                          # NEW: Fedora-specific system configs
│   ├── selinux/
│   ├── btrfs/
│   ├── wayland/
│   ├── firewalld/
│   ├── gpu/
│   └── secrets/
├── swarm_mcp.py
├── swarm_extra_tools.py
├── nvidia_key_router.py
├── ai_3d_pipeline.py
├── IMPLEMENTATION_PLAN.md
└── README.md
```

---

## 🚀 Updated Execution Order (Fedora Security-First)

```
Phase 1 (MCP Framework) 
    → Phase 2 (Agentic Skills) 
    → Phase 3 (Reasoning) 
    → Phase 4 (RAG) 
    → Phase 5 (Multi-Agent)
    → Phase 20 (Protocols)
    → Phase 27 (Fedora MAC)           ← NEW: Kernel isolation FIRST
    → Phase 28 (Fedora Btrfs)         ← NEW: Filesystem armor
    → Phase 21 (Endpoint Security)    ← Enhanced with Fedora specifics
    → Phase 29 (Fedora Wayland)       ← NEW: Desktop security
    → Phase 22 (Injection Security)
    → Phase 30 (Fedora Network)       ← NEW: Network hardening
    → Phase 6 (Inference) ← Parallel with 7,8,23,24,25,31
    → Phase 7 (Fine-tuning)
    → Phase 8 (Eval/Guardrails)
    → Phase 9 (Test-Time Compute)
    → Phase 10 (Memory)
    → Phase 23 (RAG Security)
    → Phase 24 (Sandbox Security)
    → Phase 31 (Fedora GPU)           ← NEW: Hardware acceleration
    → Phase 25 (Inference Security)
    → Phase 32 (Fedora Identity)      ← NEW: Secrets & supply chain
    → Phase 26 (Governance)
    → Phase 16 (OS Control)           ← Enhanced with Fedora specifics
    → Phase 17 (Browser Automation)
    → Phase 18 (Autonomous Loops)
    → Phase 19 (Workflows)
    → Phase 14 (Data)
    → Phase 15 (Edge)
```

**Fedora-Specific Parallel Tracks After Phase 5:**
- Track A: MAC (27) → Btrfs (28) → Endpoint (21) → Wayland (29)
- Track B: Network (30) → Injection (22) → Identity (32)
- Track C: Inference (6) → Fine-tuning (7) → GPU (31) → Inference Security (25)
- Track D: Eval (8) → Test-Time (9) → Memory (10) → RAG Security (23)
- Track E: Multimodal (11) → Tool Use (12) → Sandbox Security (24)
- Track F: OS Control (16) → Browser (17) → Autonomous (18) → Workflows (19) → Governance (26)

---

## ✅ Updated Success Criteria (Phases 27-32)

| Phase | Must-Have Deliverables |
|-------|------------------------|
| 27 | SELinux custom policy loaded, sandbox transitions working, systemd units with full hardening, bwrap wrappers, seccomp profiles, fapolicyd allowlist, Landlock sandboxing, resource control slices |
| 28 | Btrfs subvolumes created, snapper auto-snapshots on agent run, reflink cloning for tests, fscrypt per-dir encryption, OverlayFS workspace, immutable dotfiles, ZRAM+zstd+oomd tuned, Podman Quadlet rootless+read-only |
| 29 | XDG Portals for granular permissions, PipeWire virtual audio routing, ydotool/wtype with uinput isolation, KWin/GNOME window rules, wl-clipboard auto-wipe, nested compositor (cage/gamescope) for isolation |
| 30 | firewalld ai-sandbox zone with default-drop, network namespace isolation, eBPF/Tetragon monitoring, WireGuard split-tunnel via cgroup, local mitmproxy/Squid egress allowlist, systemd-resolved DoT + sinkhole, cloudflared/Tailscale ephemeral tunnels |
| 31 | ROCm/HIP/Vulkan for AMD, OpenVINO/Level Zero for Intel NPU, NVIDIA CUDA + nvidia-ctk for rootless Podman, tuned dynamic profiles, gamemode/nice scheduling, earlyoom/nohang, sysctl memory tuning |
| 32 | GNOME Keyring/KWallet secret-tool CLI (no .env), pass + GPG/YubiKey for destructive actions, age/sops encrypted configs, RPM GPG enforcement + DNF pinning, auditd rules for ~/.ssh/~/.gnupg, AIDE integrity monitoring, USBGuard hardware blocking |

---

## 📝 Notes (Final)

- **Fedora-Native:** Phases 27-32 use ONLY Fedora default tooling — no third-party daemons required
- **Security-First:** Phases 21-26 + 27-32 are CRITICAL — implement BEFORE any production exposure
- **Backward Compatibility:** All existing functionality must continue working
- **Modularity:** Each phase is independently usable
- **Observability:** Every component emits structured logs + metrics (journald + OpenTelemetry)
- **Security:** Sandbox by default, least privilege, audit trails, kernel-enforced isolation
- **Performance:** Async-first, connection pooling, caching at every layer, hardware acceleration
- **Testing:** >80% coverage target, property-based + chaos testing, Fedora CI (Copr/OBS)
- **Compliance:** Map to OWASP Top 10 for LLM, NIST AI RMF, ISO/IEC 42001, Fedora Security Guide
- **Deployment:** All Fedora configs deployable via Ansible/Butane/Ignition for immutable infrastructure

---

*This plan is a living document. Update as implementation progresses.*

---

## 🔐 Phases 33-36: Hardware/Physical Security, MCP Deep Security, Self-Healing & Human-AI Ergonomics

*These final phases complete the security stack from **hardware root of trust** to **human-in-the-loop ergonomics**, ensuring the entire chain from silicon to UX is verifiable, auditable, and interruptible.*

---

### Phase 33: Hardware, Firmware & Physical Layer Security (Fedora Laptop)
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Establishes hardware root of trust using TPM 2.0, Secure Boot, Kernel Lockdown, and physical kill-switches — the foundation all higher-layer security depends on.*

| Component | Description | Fedora Tooling |
|-----------|-------------|----------------|
| `tpm2_sealing.py` | TPM 2.0 hardware-backed secret sealing & LUKS auto-unlock binding (`tpm2-tools`, `clevis`, `clevis-luks`) | `tpm2-tools`, `clevis`, `clevis-luks`, `systemd-cryptsetup` |
| `secure_boot_mok.py` | Secure Boot + custom MOK (Machine Owner Key) signing for external kernel modules | `mokutil`, `sbctl`, `kernel-devel`, `pesign` |
| `kernel_lockdown.py` | Kernel Lockdown Mode (`integrity`/`confidentiality`) to prevent kernel memory modification by root/agent processes | `kernel`, `sysctl` (`kernel.lockdown`) |
| `thunderbolt_boltd.py` | Thunderbolt/PCIe DMA attack protection via `boltd` authorization enforcement | `boltd`, `boltctl`, `udev` rules |
| `hw_kill_switches.py` | Camera/microphone hardware/firmware kill-switch + PipeWire access lock | `pipewire`, `wireplumber`, `v4l2loopback` (virtual), `hid-api` |
| `uefi_bios_lock.py` | UEFI BIOS password & boot order lock (prevents Live USB bypass) | `efibootmgr`, `fwupdmgr`, vendor BIOS tools |

**Key Files:**
- `/etc/clevis/luks.json` — TPM2-bound LUKS policy
- `/etc/kernel/cmdline` — `lockdown=confidentiality` kernel param
- `/etc/bolt/policy.d/10-ai-agent.json` — Thunderbolt device policies
- `/etc/udev/rules.d/99-hw-killswitch.rules` — Hardware kill-switch udev rules
- `/etc/modprobe.d/hardware-lockdown.conf` — Module loading restrictions

---

### Phase 34: MCP & Multi-Agent Protocol Deep Security
**Priority:** CRITICAL | **Duration:** 4-5 days | **Files:** ~25

*Hardens the MCP, A2A, and inter-agent communication layer against tool poisoning, confused deputy attacks, and credential leakage.*

| Component | Description | Standard |
|-----------|-------------|----------|
| `mcp_tool_integrity.py` | Tool poisoning/rug-pull protection: hash verification of JSON Schema tool definitions before & after execution | Subresource Integrity (SRI), in-toto |
| `confused_deputy.py` | Cross-MCP confused deputy defense: strict token & context isolation between different MCP servers | OAuth 2.1 Token Binding |
| `oauth_pkce_mcp.py` | OAuth 2.1 + PKCE & short-lived scoped tokens for remote MCP servers | RFC 9396, RFC 7636 |
| `jsonrpc_validation.py` | Strict JSON-RPC schema validation + payload size caps on stdio/SSE transports | JSON Schema 2020-12, MCP spec |
| `a2a_crypto_signing.py` | A2A cryptographic message signing (JWT/Ed25519) + mutual authentication | JWS RFC 7515, Ed25519 |

**Key Files:**
- `.kilo/skill/mcp-security/mcp_tool_manifest.json` — Signed tool manifests with hashes
- `/etc/mcp/token-policies/` — Per-MCP-server token scopes
- `~/.config/mcp/a2a-keys/` — Ed25519 keypairs per agent identity

---

### Phase 35: Resilient Automation, Self-Healing & Disaster Recovery
**Priority:** HIGH | **Duration:** 4-5 days | **Files:** ~25

*Ensures agents survive crashes, power loss, quota exhaustion, and network failures — with automatic recovery and zero data loss.*

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| `durable_checkpointing.py` | Checkpointing & durable execution state (SQLite WAL / Temporal / LangGraph Checkpointer) for auto-resume after crash/sleep | `sqlite3` (WAL), `temporalio`, `langgraph-checkpoint` |
| `semantic_cache.py` | Semantic caching & response deduplication (save API quota & tokens on repeated similar queries) | `GPTCache`, `Redis`, `sentence-transformers` |
| `quota_orchestrator.py` | Multi-provider quota & rate-limit orchestration (auto-failover API keys / local fallback when limits exhausted) | `litellm`, `openrouter`, custom router |
| `systemd_inhibit.py` | `systemd-inhibit` power management lock (prevent laptop suspend/sleep during long agent tasks) | `systemd-inhibit`, `logind` D-Bus |
| `dead_mans_switch.py` | Dead-man's switch & watchdog timer (auto-halt & rollback agent if no heartbeat/response) | `systemd` watchdog, `asyncio` timeout |
| `immutable_backup.py` | Immutable off-site backup (`restic`/`borgbackup` to encrypted cloud) for project folders & critical configs | `restic`, `borgbackup`, `rclone`, `age` |

**Key Files:**
- `~/.config/ai-agent/checkpoints/` — SQLite WAL checkpoints per task
- `/etc/systemd/system/ai-agent-watchdog.service` — Watchdog timer unit
- `~/.config/restic/ai-projects/` — Restic repo config
- `~/.config/borg/ai-configs/` — Borg repo config

---

### Phase 36: Human-AI Ergonomics, Audit & Kill-Switch UX
**Priority:** CRITICAL | **Duration:** 3-4 days | **Files:** ~20

*Provides the human operator with instant visibility, control, and the ultimate "big red button" — making the agent system transparent and interruptible at all times.*

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| `global_kill_switch.py` | Hardware global kill-switch hotkey (compositor-level keyboard shortcut → SIGKILL entire agent process tree instantly) | `ydotool`/`wtype` (Wayland), `xbindkeys` (X11), `systemd` cgroup kill |
| `desktop_hud.py` | Real-time desktop HUD / Waybar / Top-bar indicator (active agents, tokens used, network/file access status) | `waybar`, `eww`, `ags`, `gtk4-layer-shell` |
| `crypto_ledger.py` | Cryptographic action ledger & diff digest (daily summary: all files changed, commands run, domains contacted) | `git` diff, `merkle tree`, `sigstore` |
| `progressive_trust.py` | Progressive Trust Levels: Read-Only → Sandbox Write → Supervised Host → Autonomous (configurable per agent) | Policy engine, `opa`, `casbin` |

**Key Files:**
- `~/.config/waybar/modules/ai-agent.json` — Waybar module config
- `/etc/udev/rules.d/99-ai-killswitch.rules` — Hardware hotkey udev rule
- `~/.config/ai-agent/ledger/` — Daily signed action logs
- `/etc/ai-agent/trust-policies/` — Trust level definitions per agent

---

## 📦 Final Repository Structure (All 36 Phases)

```
kilo-swarm/
├── .kilo/
│   ├── skill/
│   │   ├── ai-3d-pipeline/
│   │   ├── mcp-servers/
│   │   ├── agentic-skills/
│   │   ├── reasoning/
│   │   ├── rag/
│   │   ├── orchestration/
│   │   ├── inference/
│   │   ├── training/
│   │   ├── evaluation/
│   │   ├── test_time_compute/
│   │   ├── memory/
│   │   ├── multimodal/
│   │   ├── tool_use/
│   │   ├── security/
│   │   ├── data_engineering/
│   │   ├── edge/
│   │   ├── os_control/
│   │   ├── browser_automation/
│   │   ├── autonomous/
│   │   ├── workflows/
│   │   ├── protocols/
│   │   ├── endpoint_security/
│   │   ├── injection_security/
│   │   ├── rag_security/
│   │   ├── sandbox_security/
│   │   ├── inference_security/
│   │   ├── governance/
│   │   ├── fedora_mac/
│   │   ├── fedora_btrfs/
│   │   ├── fedora_wayland/
│   │   ├── fedora_network/
│   │   ├── fedora_gpu/
│   │   ├── fedora_identity/
│   │   ├── hardware_security/       # NEW: Phase 33
│   │   ├── mcp_deep_security/       # NEW: Phase 34
│   │   ├── self_healing/            # NEW: Phase 35
│   │   └── human_ergonomics/        # NEW: Phase 36
│   ├── mcp_gateway.py
│   └── config.yaml
├── mcp_servers/
├── skills/
├── tests/
├── docs/
├── scripts/
├── fedora/
│   ├── selinux/
│   ├── btrfs/
│   ├── wayland/
│   ├── firewalld/
│   ├── gpu/
│   ├── secrets/
│   ├── hardware/                  # NEW: Phase 33 configs
│   ├── mcp_security/              # NEW: Phase 34 configs
│   ├── resilience/                # NEW: Phase 35 configs
│   └── ux/                        # NEW: Phase 36 configs
├── swarm_mcp.py
├── swarm_extra_tools.py
├── nvidia_key_router.py
├── ai_3d_pipeline.py
├── IMPLEMENTATION_PLAN.md
└── README.md
```

---

## 🚀 Final Execution Order (Complete 36-Phase Critical Path)

```
Phase 1 (MCP Framework) 
    → Phase 2 (Agentic Skills) 
    → Phase 3 (Reasoning) 
    → Phase 4 (RAG) 
    → Phase 5 (Multi-Agent)
    → Phase 20 (Protocols)
    → Phase 27 (Fedora MAC)
    → Phase 28 (Fedora Btrfs)
    → Phase 33 (Hardware/Firmware)       ← NEW: Hardware root of trust FIRST
    → Phase 21 (Endpoint Security)
    → Phase 29 (Fedora Wayland)
    → Phase 22 (Injection Security)
    → Phase 34 (MCP Deep Security)       ← NEW: Protocol hardening
    → Phase 30 (Fedora Network)
    → Phase 6 (Inference) ← Parallel with 7,8,23,24,25,31
    → Phase 7 (Fine-tuning)
    → Phase 8 (Eval/Guardrails)
    → Phase 9 (Test-Time Compute)
    → Phase 10 (Memory)
    → Phase 23 (RAG Security)
    → Phase 24 (Sandbox Security)
    → Phase 31 (Fedora GPU)
    → Phase 25 (Inference Security)
    → Phase 32 (Fedora Identity)
    → Phase 26 (Governance)
    → Phase 35 (Self-Healing)            ← NEW: Resilience
    → Phase 36 (Human Ergonomics)        ← NEW: Kill-switch & HUD
    → Phase 16 (OS Control)
    → Phase 17 (Browser Automation)
    → Phase 18 (Autonomous Loops)
    → Phase 19 (Workflows)
    → Phase 14 (Data)
    → Phase 15 (Edge)
```

---

## ✅ Final Success Criteria (Phases 33-36)

| Phase | Must-Have Deliverables |
|-------|------------------------|
| 33 | TPM2 secret sealing + LUKS auto-unlock, Secure Boot + MOK signing, Kernel Lockdown=confidentiality, boltd Thunderbolt authorization, HW camera/mic kill-switch + PipeWire lock, UEFI BIOS password + boot lock |
| 34 | MCP tool hash verification (pre/post exec), cross-MCP token/context isolation, OAuth 2.1+PKCE for remote MCP, JSON-RPC strict schema + size caps, A2A Ed25519/JWT signing + mutual auth |
| 35 | SQLite WAL/Temporal/LangGraph checkpointing auto-resume, semantic cache deduplication, multi-provider quota failover, systemd-inhibit suspend block, dead-man's watchdog auto-rollback, restic/borg encrypted off-site backup |
| 36 | Compositor-level global kill-switch (SIGKILL tree), Waybar/AGS real-time HUD (agents/tokens/net/files), cryptographic daily ledger (files/cmds/domains), progressive trust levels (RO→Sandbox→Supervised→Auto) |

---

## 📝 Final Notes

- **Complete Stack:** 36 phases covering **hardware → firmware → kernel → OS → runtime → protocol → agent → human**
- **Fedora-Native:** Phases 27-33 use ONLY Fedora default tooling
- **Security-First:** Phases 21-26 + 27-36 are CRITICAL — implement BEFORE any production exposure
- **Backward Compatibility:** All existing functionality must continue working
- **Modularity:** Each phase is independently usable
- **Observability:** Every component emits structured logs + metrics (journald + OpenTelemetry)
- **Security:** Sandbox by default, least privilege, audit trails, kernel-enforced isolation, hardware root of trust
- **Performance:** Async-first, connection pooling, caching at every layer, hardware acceleration
- **Testing:** >80% coverage target, property-based + chaos testing, Fedora CI (Copr/OBS)
- **Compliance:** OWASP Top 10 LLM, NIST AI RMF, ISO/IEC 42001, Fedora Security Guide, Common Criteria EAL4+
- **Deployment:** All configs deployable via Ansible/Butane/Ignition for immutable infrastructure
- **Human-in-the-Loop:** Phase 36 ensures the operator always has visibility and the ultimate kill-switch

---

*This plan is a living document. Update as implementation progresses.*
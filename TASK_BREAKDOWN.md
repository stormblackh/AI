# kilo-swarm N-AI v8 — Detailed Task Breakdown (All 36 Phases)

**Version:** 8.0  
**Date:** 2026-12-17  
**Purpose:** Granular task decomposition for parallel sub-agent execution  
**Format:** Each task = one sub-agent work unit (1-4 hours estimated)

---

## 📋 Phase 1: MCP Server Framework & Infrastructure (Foundation)

### 1.1 Core Infrastructure
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P1-T1 | Create `mcp_server_base.py` — Abstract base class with stdio/HTTP transports, JSON-RPC 2.0 compliance, lifecycle management | 4 | — |
| P1-T2 | Create `mcp_registry.py` — Server discovery (filesystem + env), health checks (/health endpoint), load balancing (round-robin + least-loaded) | 4 | P1-T1 |
| P1-T3 | Create `mcp_gateway.py` — Unified entry point: routing, auth (API key + JWT), rate-limiting (token bucket), request/response logging, metrics (Prometheus) | 6 | P1-T1, P1-T2 |
| P1-T4 | Create `mcp_config.yaml` — Declarative server config: name, transport, command, env, capabilities, health_check, rate_limit | 2 | P1-T1 |
| P1-T5 | Update `swarm_mcp.py` — Dynamic MCP loader: scan `mcp_servers/`, register tools, proxy calls via gateway | 4 | P1-T1, P1-T3 |

### 1.2 Port Existing Tools to MCP Servers
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P1-T6 | `swarm_shell_mcp.py` — Shell execution with guard, timeout, env injection | 2 | P1-T1 |
| P1-T7 | `swarm_git_mcp.py` — Git operations (add, commit, push, pull, branch, diff, log, status) | 2 | P1-T1 |
| P1-T8 | `swarm_db_mcp.py` — SQLite/PostgreSQL/MySQL/MongoDB query + schema | 3 | P1-T1 |
| P1-T9 | `swarm_websearch_mcp.py` — DuckDuckGo/Bing search with fallback | 2 | P1-T1 |
| P1-T10 | `swarm_http_mcp.py` — Full HTTP client (all methods, headers, auth, timeout) | 2 | P1-T1 |
| P1-T11 | `swarm_vision_mcp.py` — Image analysis via router (VLM) + Ollama fallback | 3 | P1-T1 |
| P1-T12 | `swarm_deploy_mcp.py` — SSH, rsync, docker compose, docker | 3 | P1-T1 |
| P1-T13 | `swarm_cron_mcp.py` — Cron management (list, add, remove, run_now, pause) | 2 | P1-T1 |
| P1-T14 | `swarm_watch_mcp.py` — File watcher (add, list, remove, events) | 2 | P1-T1 |
| P1-T15 | `swarm_status_mcp.py` — Router dashboard (key status, queue, cooldown) | 2 | P1-T1 |

### 1.3 New MCP Servers (Priority 1)
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P1-T16 | `context7_mcp.py` — Context7 docs lookup (resolve library ID → query docs) | 3 | P1-T1 |
| P1-T17 | `sequential_thinking_mcp.py` — Step-by-step reasoning tool (input: problem → output: steps) | 2 | P1-T1 |
| P1-T18 | `filesystem_ripgrep_mcp.py` — Fast file search (glob + ripgrep) with regex, context, filters | 3 | P1-T1, ripgrep binary |
| P1-T19 | `git_github_mcp.py` — GitHub/GitLab API (issues, PRs, repos, actions, releases) | 4 | P1-T1, gh CLI / API token |
| P1-T20 | `playwright_mcp.py` — Browser automation (navigate, click, type, screenshot, evaluate, PDF) | 5 | P1-T1, Playwright + browsers |

### 1.4 New MCP Servers (Priority 2)
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P1-T21 | `browserbase_firecrawl_mcp.py` — Cloud browser (Browserbase) + web scraping (Firecrawl) | 4 | P1-T1, API keys |
| P1-T22 | `search_mcp.py` — Unified search: Brave, Tavily, Exa with fallback | 3 | P1-T1, API keys |
| P1-T23 | `database_mcp.py` — PostgreSQL, MySQL, SQLite, Supabase (connection pooling, transactions) | 4 | P1-T1, psycopg/pymysql/supabase-py |
| P1-T24 | `vector_mcp.py` — MongoDB, Redis, Qdrant vector ops (upsert, search, delete, collections) | 4 | P1-T1, pymongo/redis/qdrant-client |
| P1-T25 | `memory_kg_mcp.py` — Memory + Knowledge Graph (Graphiti/Zep: episodes, entities, relations) | 5 | P1-T1, graphiti-core/zep-python |

### 1.5 New MCP Servers (Priority 3)
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P1-T26 | `docker_k8s_mcp.py` — Docker (containers, images, networks, volumes) + Kubernetes (pods, services, deployments) | 5 | P1-T1, docker-py/kubernetes-py |
| P1-T27 | `cloud_mcp.py` — AWS (boto3), Cloudflare, Vercel deployments | 4 | P1-T1, boto3/cloudflare/vercel SDKs |
| P1-T28 | `observability_mcp.py` — Sentry, Datadog, Grafana (metrics, logs, traces, alerts) | 4 | P1-T1, SDKs |
| P1-T29 | `collab_mcp.py` — Slack, Discord, Notion, Linear, Jira (messages, issues, pages) | 5 | P1-T1, SDKs |
| P1-T30 | `figma_mcp.py` — Figma design tokens, components, file export | 3 | P1-T1, figma-py |
| P1-T31 | `lsp_mcp.py` — Language Server Protocol (hover, goto definition, references, diagnostics) | 4 | P1-T1, python-lsp-server/jedi |
| P1-T32 | `e2b_sandbox_mcp.py` — Secure code execution sandbox (E2B Code Interpreter) | 4 | P1-T1, e2b-code-interpreter |
| P1-T33 | `obsidian_gdrive_mcp.py` — Obsidian vault sync + Google Drive backup | 3 | P1-T1, obsidian-api/google-drive-api |
| P1-T34 | `security_mcp.py` — Semgrep (SAST), Snyk (deps) scanning | 3 | P1-T1, semgrep/snyk CLI |

---

## 📋 Phase 2: Agentic Skills & Custom Rules System

### 2.1 Core Skill Infrastructure
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T1 | Create `skill_registry.py` — Dynamic skill loading (YAML/TOML), versioning (semver), dependencies (DAG), hot-reload | 4 | — |
| P2-T2 | Create skill template generator — `skill_templates/` with cookiecutter-style scaffolding | 2 | P2-T1 |
| P2-T3 | Extend `.kilo/skill/` structure — Add `manifest.yaml` schema (name, version, deps, tools, permissions) | 2 | P2-T1 |

### 2.2 Plan-Act Separation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T4 | `plan_act_separator.py` — Architect (planner) ↔ Executor separation with plan validation gate | 4 | P2-T1 |
| P2-T5 | Plan schema — Structured plan format (steps, deps, tools, risks, rollback) with JSON Schema | 2 | P2-T4 |
| P2-T6 | Plan validation — Pre-execution checks: scope, deps, permissions, resource estimates | 3 | P2-T4, P2-T5 |

### 2.3 TDD Loop Automation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T7 | `tdd_loop.py` — Red-Green-Refactor automation: generate test → run (fail) → implement → run (pass) → refactor → verify | 5 | P2-T1 |
| P2-T8 | Test generation — LLM-powered test creation from specs (unit, integration, property-based) | 4 | P2-T7 |
| P2-T9 | Coverage gate — Enforce minimum coverage per module, fail build if below threshold | 2 | P2-T7 |

### 2.4 Self-Correction & Reflection
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T10 | `self_correction.py` — Reflection loop: critique → fix → verify (max N iterations, convergence detection) | 4 | P2-T1 |
| P2-T11 | Critique generator — Multi-perspective critique (correctness, security, performance, style) | 3 | P2-T10 |
| P2-T12 | Fix applicator — AST-aware patch application with rollback on test failure | 3 | P2-T10 |

### 2.5 Editing & Code Intelligence
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T13 | `diff_editor.py` — Unified diff + search/replace with AST awareness (tree-sitter) | 4 | P2-T1 |
| P2-T14 | `ast_repomap.py` — Repository map: symbols, deps, call graph, entry points (tree-sitter multi-lang) | 5 | P2-T1 |
| P2-T15 | `lint_gate.py` — Auto-lint (ruff), type-check (mypy/pyright), format (ruff format) pre-commit gate | 3 | P2-T1 |

### 2.6 Execution Capture & HITL
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T16 | `terminal_capture.py` — PTY capture: stdout/stderr/exit code, structured log (JSONL), error pattern detection | 3 | P2-T1 |
| P2-T17 | `hitl_checkpoints.py` — Human-in-the-loop approval gates: risk-tiered (auto/confirm/deny), timeout, audit trail | 4 | P2-T1 |

### 2.7 Task Management & Context
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T18 | `task_decomposer.py` — Hierarchical breakdown: goal → milestones → tasks → sub-tasks (checklist with deps) | 4 | P2-T1 |
| P2-T19 | `context_pruner.py` — Auto-summarization (LLMLingua), context window mgmt (priority-based retention) | 4 | P2-T1 |
| P2-T20 | `guardrails.py` — Scope-lock (file/path allowlist), dependency verification (version pinning), atomic commit protocol | 3 | P2-T1 |

### 2.8 Memory Bank
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P2-T21 | `memory_bank.py` — Persistent project state: `.clinerules` (rules), `AGENTS.md` (agent configs), `MEMORY.md` (facts, decisions, patterns) | 3 | P2-T1 |
| P2-T22 | Memory sync — Cross-session persistence, conflict resolution (last-write-wins + manual merge) | 2 | P2-T21 |

---

## 📋 Phase 3: Reasoning Frameworks

### 3.1 Core Abstraction
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T1 | `reasoning_engine.py` — Base class `ReasoningEngine`: interface (reason, act, reflect), pluggable strategies, trace logging | 3 | — |
| P3-T2 | `reasoning_trace.py` — Structured trace format (JSONL): step, type, input, output, confidence, duration, metadata | 2 | P3-T1 |

### 3.2 Chain-of-Thought Variants
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T3 | `cot_engine.py` — Standard CoT: explicit trace, verbal reinforcement, confidence scoring | 3 | P3-T1 |
| P3-T4 | `zero_shot_cot.py` — "Let's think step by step" auto-injection for zero-shot tasks | 2 | P3-T1 |
| P3-T5 | `auto_cot.py` — Automatic CoT example generation (bootstrap few-shot from task description) | 3 | P3-T1 |

### 3.3 Tree/Graph/Skeleton Reasoning
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T6 | `tot_engine.py` — Tree-of-Thoughts: BFS/DFS with backtracking, state evaluation, pruning | 5 | P3-T1 |
| P3-T7 | `got_engine.py` — Graph-of-Thoughts: DAG reasoning, multi-path merging, shared sub-thoughts | 5 | P3-T1 |
| P3-T8 | `sot_engine.py` — Skeleton-of-Thought: parallel skeleton generation + parallel expansion + merge | 4 | P3-T1 |

### 3.4 Action-Oriented Reasoning
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T9 | `react_engine.py` — ReAct loop: Thought → Action → Observation → ... (tool integration) | 4 | P3-T1, P1 (tools) |
| P3-T10 | `reflexion.py` — Reflexion + Self-Refine: verbal feedback → revision → verification (iterative) | 4 | P3-T1 |
| P3-T11 | `step_back.py` — Step-Back Prompting: abstraction → reasoning → concretization | 3 | P3-T1 |

### 3.5 Verification & Density
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T12 | `cove.py` — Chain-of-Verification: generate verification questions → answer → revise | 3 | P3-T1 |
| P3-T13 | `cod.py` — Chain-of-Density: iterative summarization with increasing density | 3 | P3-T1 |
| P3-T14 | `least_to_most.py` — Least-to-Most: decompose → solve subproblems → compose | 3 | P3-T1 |

### 3.6 Structured Output & Framing
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T15 | `structured_output.py` — JSON Schema / Pydantic / Outlines / XGrammar constrained generation | 4 | P3-T1 |
| P3-T16 | `persona_framing.py` — Role/persona + negative constraints (system prompt templates) | 2 | P3-T1 |
| P3-T17 | `context_anchoring.py` — Anti Lost-in-the-Middle: position-aware attention, key info injection | 3 | P3-T1 |

### 3.7 Meta-Prompting & Consensus
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P3-T18 | `meta_prompting.py` — DSPy/TextGrad style: prompt optimization via gradient descent on prompts | 5 | P3-T1 |
| P3-T19 | `contrastive_decoding.py` — Self-consistency: majority voting, weighted confidence, contrastive decoding | 4 | P3-T1 |

---

## 📋 Phase 4: RAG & Context Engineering

### 4.1 Search & Retrieval
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P4-T1 | `hybrid_search.py` — Dense (BGE/ColBERT) + Sparse (BM25) fusion with reciprocal rank fusion (RRF) | 5 | sentence-transformers, rank-bm25 |
| P4-T2 | `cross_encoder_rerank.py` — BGE-Reranker / Cohere Rerank / ColBERT reranking (batch inference) | 4 | FlagEmbedding, cohere |
| P4-T3 | `multi_query.py` — Query expansion (LLM rewrite), decomposition (sub-questions), HyDE (hypothetical docs) | 4 | P3 (reasoning) |

### 4.2 Chunking & Indexing
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|------------|
| P4-T4 | `ast_chunker.py` — Semantic + AST-aware code chunking (tree-sitter: functions, classes, modules) | 5 | tree-sitter |
| P4-T5 | `parent_document.py` — Parent-Document retriever + Small-to-Big (child→parent expansion) | 4 | P4-T1 |
| P4-T6 | `late_chunking.py` — Late chunking for long docs (embed full → chunk → aggregate) | 3 | — |

### 4.3 Advanced RAG Patterns
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P4-T7 | `graphrag.py` — Knowledge Graph + Vector retrieval (Graphiti/Neo4j: entities, relations, communities) | 6 | graphiti-core |
| P4-T8 | `agentic_rag.py` — Self-RAG / CRAG: retrieve → grade → rewrite → generate (ReAct loop) | 5 | P3-T9, P4-T1 |
| P4-T9 | `contextual_retrieval.py` — Anthropic-style: contextual embeddings (doc + chunk context) | 4 | P4-T1 |
| P4-T10 | `metadata_filter.py` — Time-decay weighting, metadata filtering (tags, source, author, date) | 3 | P4-T1 |

### 4.4 Optimization & Pipeline
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P4-T11 | `context_compression.py` — LLMLingua / selective context (token budget allocation) | 4 | llmlingua |
| P4-T12 | `prompt_cache.py` — Prefix caching + prompt caching (Redis + vLLM prefix cache) | 3 | Redis, vLLM |
| P4-T13 | `rag_pipeline.py` — Unified orchestration: ingest → index → retrieve → rerank → generate → verify | 5 | P4-T1 to P4-T12 |

---

## 📋 Phase 5: Multi-Agent Orchestration

### 5.1 Routing & Coordination
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P5-T1 | `model_router.py` — Semantic + complexity-based routing (small→large fallback, confidence threshold) | 4 | P3 |
| P5-T2 | `cascade_router.py` — Cascade routing with cost/quality tradeoff, automatic escalation | 3 | P5-T1 |

### 5.2 Parallel Patterns
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P5-T3 | `map_reduce.py` — Map-Reduce: partition → parallel workers → aggregate (asyncio + semaphore) | 4 | P1 (tools) |
| P5-T4 | `speculative_exec.py` — Parallel tool pre-fetching: predict next tools, execute speculatively | 4 | P1 (tools) |

### 5.3 Quality Patterns
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P5-T5 | `adversarial_debate.py` — Generator-Critic: propose → critique → revise (multi-round) | 4 | P2-T10 (critique) |
| P5-T6 | `ensemble_voting.py` — Blind ensemble + LLM-as-Judge: weighted voting, pairwise comparison | 4 | P3-T19 |

### 5.4 Hierarchical & Stateful
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P5-T7 | `hierarchical_supervisor.py` — Supervisor-Worker (LangGraph-style): plan → delegate → monitor → aggregate | 5 | P2-T18 |
| P5-T8 | `state_machine.py` — Cyclic graph workflow: nodes, edges, conditions, checkpoints, human-in-loop | 5 | P2-T17 |
| P5-T9 | `swarm_handoff.py` — Decentralized swarm: agent registry, capability advertising, handoff protocol | 4 | P20 (protocols) |

### 5.5 Specialized Patterns
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P5-T10 | `pal_executor.py` — Program-Aided Language: LLM writes Python → execute in sandbox → return result | 4 | P24 (sandbox) |
| P5-T11 | `moa.py` — Mixture-of-Agents: layered (proposers → aggregators), quality improves per layer | 4 | P5-T6 |
| P5-T12 | `orchestrator.py` — Unified coordinator: pattern selection, resource allocation, observability | 5 | P5-T1 to P5-T11 |

---

*Document continues with Phases 6-36...*

---

## 📋 Phase 6: Inference Engine & Decoding Optimization

### 6.1 Sampling & Decoding
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P6-T1 | `dynamic_sampling.py` — Temperature/Top-P/Min-P scheduling (adaptive per task, entropy-based) | 3 | — |
| P6-T2 | `constrained_decoding.py` — GBNF/Regex/CFG grammar enforcement (Outlines/Guidance integration) | 4 | Outlines, Guidance |
| P6-T3 | `penalty_tuning.py` — Repetition/Frequency/Presence penalty auto-tuning (per model/task) | 3 | — |

### 6.2 Speculative & Accelerated Decoding
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P6-T4 | `speculative_decoding.py` — Medusa/EAGLE heads: draft model → target model verification (vLLM/SGLang) | 6 | vLLM, SGLang |
| P6-T5 | `flash_attention.py` — FlashAttention-2/3 integration (xFormers, FlashAttn kernels) | 5 | xFormers, flash-attn |
| P6-T6 | `paged_attention.py` — PagedAttention + Continuous Batching (vLLM/SGLang block manager) | 5 | vLLM, SGLang |

### 6.3 Quantization
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P6-T7 | `kv_cache_quant.py` — FP8/Q8_0/Q4_0 KV cache quantization (vLLM FP8 KV cache) | 4 | vLLM |
| P6-T8 | `weight_quant.py` — AWQ/GPTQ/EXL2/GGUF weight quantization (AutoAWQ, AutoGPTQ, llama.cpp) | 5 | AutoAWQ, AutoGPTQ, llama.cpp |
| P6-T9 | `activation_quant.py` — FP8/INT8 activation quantization (smoothquant, AWQ) | 4 | — |

### 6.4 Distributed & Long Context
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P6-T10 | `disaggregated.py` — Prefill/Decode disaggregation (separate GPU pools, vLLM) | 5 | vLLM |
| P6-T11 | `yarn_rope.py` — YaRN/RoPE scaling (long context: 32K→128K+, interpolation) | 4 | — |
| P6-T12 | `tensor_parallel.py` — Tensor + Pipeline parallelism (Megatron-LM, vLLM TP) | 5 | Megatron, vLLM |
| P6-T13 | `thinking_budget.py` — Reasoning effort scaling (low/med/high thinking tokens, o1-style) | 3 | — |

### 6.5 Unified Gateway
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P6-T14 | `inference_gateway.py` — Unified API: model registry, load balancing, streaming, metrics, fallback | 5 | P6-T1 to P6-T13 |

---

## 📋 Phase 7: Fine-Tuning & Alignment Pipeline

### 7.1 Training Infrastructure
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P7-T1 | `training_pipeline.py` — Unified orchestrator: data → config → train → eval → export → deploy | 5 | — |
| P7-T2 | Data pipeline — Preprocessing, tokenization, packing, sharding (HuggingFace datasets, tokenizers) | 4 | — |
| P7-T3 | Experiment tracking — W&B, MLflow, TensorBoard integration (config, metrics, artifacts) | 3 | wandb, mlflow |

### 7.2 Supervised & LoRA Fine-Tuning
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P7-T4 | `sft_trainer.py` — Supervised Fine-Tuning (TRL SFTTrainer, packing, gradient checkpointing) | 5 | TRL, PEFT |
| P7-T5 | `lora_trainer.py` — LoRA/QLoRA/DoRA (PEFT: r, alpha, target_modules, bitsandbytes 4-bit) | 5 | PEFT, bitsandbytes |
| P7-T6 | QLoRA optimization — NF4 quantization, double quantization, paged optimizers | 4 | bitsandbytes |

### 7.3 Preference Optimization
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P7-T7 | `dpo_trainer.py` — Direct Preference Optimization (TRL DPOTrainer, beta, reference model) | 5 | TRL |
| P7-T8 | `grpo_trainer.py` — Group Relative Policy Optimization (multi-sample, advantage normalization) | 5 | Custom |
| P7-T9 | `orpo_trainer.py` — Odds Ratio Preference Optimization (single-stage, no reference model) | 4 | Custom |
| P7-T10 | `kto_trainer.py` — Kahneman-Tversky Optimization (binary feedback, prospect theory) | 4 | Custom |

### 7.4 RLHF & Reward Models
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P7-T11 | `rlhf_trainer.py` — RLHF/RLAIF (PPO: actor, critic, reward model, KL penalty) | 6 | TRL, OpenRLHF |
| P7-T12 | `prm_orm.py` — Process Reward Models (step-level) vs Outcome Reward Models (final answer) | 5 | Custom |

### 7.5 Data & Model Operations
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P7-T13 | `synthetic_data.py` — Rejection sampling, synthetic generation (self-instruct, evol-instruct) | 4 | P3 (reasoning) |
| P7-T14 | `distillation.py` — Knowledge Distillation (Teacher→Student: logits, hidden states, progressive) | 4 | — |
| P7-T15 | `model_merging.py` — SLERP/TIES/DARE merging (mergekit, task arithmetic, Frankenmerges) | 4 | mergekit |

---

## 📋 Phase 8: Evaluation, Guardrails & Observability

### 8.1 Automated Evaluation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P8-T1 | `auto_evals.py` — Golden dataset regression: test cases, expected outputs, pass/fail, diff | 4 | — |
| P8-T2 | `llm_judge.py` — LLM-as-a-Judge: pairwise rubric (criteria, weights), calibration, confidence | 5 | P3 (reasoning) |
| P8-T3 | `code_sandbox.py` — Deterministic execution: E2B/Docker, timeout, resource limits, output capture | 4 | P24 (sandbox) |

### 8.2 Guardrails & Safety
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P8-T4 | `guardrails.py` — NeMo Guardrails (colang flows) + Llama Guard (content classification) | 5 | nemo-guardrails, llama-guard |
| P8-T5 | `hallucination_check.py` — Groundedness: RAGAS (faithfulness, answer relevance), TruLens | 4 | ragas, trulens |

### 8.3 Observability & Caching
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P8-T6 | `semantic_cache.py` — GPTCache/Redis: embedding-based lookup, TTL, similarity threshold | 4 | GPTCache, Redis |
| P8-T7 | `telemetry.py` — OpenTelemetry: traces (spans), metrics (tokens, latency, cost), logs (structured) | 5 | opentelemetry-python |
| P8-T8 | `ab_testing.py` — A/B prompt/model: traffic split, statistical significance, shadow testing | 4 | — |
| P8-T9 | `eval_harness.py` — Unified runner: suite discovery, parallel execution, report (HTML/JSON) | 4 | P8-T1 to P8-T8 |

---

## 📋 Phase 9: Test-Time Compute & Inference Scaling

### 9.1 Search & Verification
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P9-T1 | `best_of_n.py` — Best-of-N: generate N → verify (PRM/ORM) → select best (weighted confidence) | 4 | P7-T12 (PRM) |
| P9-T2 | `mcts.py` — Monte Carlo Tree Search: selection (UCT), expansion, simulation, backprop (LLM as policy) | 6 | P3-T6 (ToT) |
| P9-T3 | `beam_search_prm.py` — Beam Search + PRM: step-level scoring, pruning, diversity penalty | 5 | P7-T12 |

### 9.2 Adaptive & Recursive
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P9-T4 | `verifier_guided.py` — Verifier-guided search: step-level verification, early pruning, backtracking | 5 | P9-T2 |
| P9-T5 | `recursive_refine.py` — Recursive self-improvement: critique → revise → verify (iterative, convergence) | 4 | P2-T10 |
| P9-T6 | `adaptive_compute.py` — Dynamic compute: thinking budget per query (complexity estimator → token allocation) | 4 | P6-T13 |
| P9-T7 | `weighted_voting.py` — Majority voting with weighted confidence (per-agent, per-task calibration) | 3 | P3-T19 |

---

## 📋 Phase 10: Long-Term Memory & State Management

### 10.1 Memory Types
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P10-T1 | `episodic_memory.py` — Interaction history: timestamped events, conversations, decisions (vector + SQL) | 4 | P4 (RAG) |
| P10-T2 | `semantic_memory.py` — Structured facts: entities, relations, concepts (KG + vector, deduplication) | 5 | P4-T7 (GraphRAG) |
| P10-T3 | `procedural_memory.py` — Learned skills: code patterns, tool sequences, workflows (embedding + exec trace) | 4 | P2-T21 |

### 10.2 Memory Management
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P10-T4 | `memgpt_manager.py` — MemGPT/Letta: virtual context (main + recall), memory pressure, compaction | 6 | P10-T1 to P10-T3 |
| P10-T5 | `zep_mem0.py` — Zep/Mem0: automated extraction (entities, relations), consolidation, decay | 5 | zep-python, mem0ai |
| P10-T6 | `temporal_kg.py` — Graphiti: temporal KG (valid-from/to, events, evolution queries) | 5 | graphiti-core |
| P10-T7 | `memory_decay.py` — Decay (time/access), deduplication (simhash), conflict resolution (source priority) | 4 | P10-T1 to P10-T3 |
| P10-T8 | `scratchpad.py` — Cross-session state: checkpoints, working memory, task continuity | 3 | P10-T4 |

---

## 📋 Phase 11: Multimodal, Vision & Audio

### 11.1 Vision & Visual Prompting
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P11-T1 | `som_prompting.py` — Set-of-Mark: bounding box detection + numbering overlay (Florence-2/Grounding DINO) | 5 | Florence-2, Grounding DINO |
| P11-T2 | `grounding_roi.py` — Grounding + RoI cropping: referential segmentation, region extraction | 4 | SAM, Grounding DINO |
| P11-T3 | `ocr_layout.py` — OCR + Layout-aware parsing: Docling/Marker (tables, forms, reading order) | 5 | Docling, Marker |

### 11.2 Video & Multimodal Embeddings
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P11-T4 | `video_keyframe.py` — Keyframe sampling (scene detection), temporal token compression (Video-LLaMA) | 4 | Video-LLaMA, scene-detect |
| P11-T5 | `multimodal_embed.py` — ColPali/ColQwen: late-interaction embeddings (image + text joint) | 5 | ColPali, ColQwen |

### 11.3 Audio & Speech
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P11-T6 | `speech_streaming.py` — Speech-to-Speech low-latency: WebRTC, VAD, streaming ASR/TTS (Whisper, Coqui) | 6 | WebRTC, Whisper, Coqui TTS |
| P11-T7 | `vad_bargein.py` — Voice Activity Detection + Barge-in: interrupt handling, turn-taking | 4 | Silero VAD, WebRTC |
| P11-T8 | `audio_diarization.py` — Speaker diarization (pyannote) + emotion/prosody conditioning | 5 | pyannote.audio |

---

## 📋 Phase 12: Tool Use, Function Calling & Computer Use

### 12.1 Tool Execution
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P12-T1 | `parallel_tools.py` — Parallel/batch execution: asyncio.gather, semaphore, error aggregation | 3 | P1 (MCP) |
| P12-T2 | `code_act.py` — Code-Act: LLM writes Python → exec in sandbox → return result (multi-tool orchestration) | 5 | P24 (sandbox) |
| P12-T3 | `tool_rag.py` — Dynamic tool discovery: semantic search (tool descriptions → embeddings → retrieve) | 4 | P4 (RAG) |

### 12.2 Optimization & Safety
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P12-T4 | `tool_minification.py` — Schema minification: remove unused params, compress descriptions, token budget | 3 | P1 (MCP) |
| P12-T5 | `idempotency.py` — Idempotency keys + dry-run: preview diff, simulate, confirm before execute | 4 | P2-T17 (HITL) |

### 12.3 Computer Use (GUI/OS)
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P12-T6 | `gui_grounding.py` — Screen parsing (OCR + icon detection) → mouse/keyboard actions (pyautogui/ydotool) | 6 | P11-T1, P11-T3, P16 |
| P12-T7 | `accessibility_tree.py` — DOM/UIA tree parsing: element roles, states, actions (AT-SPI, UI Automation) | 5 | P16, P29 (Wayland) |
| P12-T8 | `auto_retry.py` — Exponential backoff + error parsing: classify (transient/permanent), retry policy | 3 | P1 (MCP) |

---

## 📋 Phase 13: AI Security, Sandboxing & Red-Teaming

### 13.1 Sandboxing
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P13-T1 | `microvm_sandbox.py` — Firecracker/Kata/Cloud Hypervisor: microVM launch, snapshot, network, storage | 6 | firecracker, kata-containers |
| P13-T2 | `gvisor_wasi.py` — gVisor (user-space kernel) + WASI (wasmtime/wasmer) capability-based sandboxes | 5 | gvisor, wasmtime |

### 13.2 Injection & Quarantine
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P13-T3 | `prompt_injection.py` — Classifiers: Lakera Guard, Prompt Guard, DeBERTa fine-tuned (ONNX runtime) | 5 | transformers, onnxruntime |
| P13-T4 | `dual_llm.py` — Dual-LLM quarantine: privileged planner (trusted) ↔ untrusted reader (sandboxed) | 4 | P13-T3 |

### 13.3 Permissions & Provenance
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P13-T5 | `privilege_separation.py` — Least-privilege tool perms: read-only auto-approve, write/delete/network HITL | 3 | P2-T17, P2-T20 |
| P13-T6 | `pii_redaction.py` — PII masking: Presidio (NER), regex, replacement (tokenization) | 4 | microsoft-presidio |
| P13-T7 | `watermarking.py` — Output watermarking: Kirchenbauer (logits), provenance (C2PA) | 4 | — |
| P13-T8 | `canary_tokens.py` — Canary injection: honeytokens in context, exfiltration tripwires | 3 | P22 |

### 13.4 Red-Teaming
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P13-T9 | `red_teaming.py` — Automated fuzzing: Garak (prompts), PyRIT (multi-turn), custom attack library | 6 | garak, pyrit |

---

## 📋 Phase 14: Data Engineering & Context Hygiene

| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P14-T1 | `token_efficient.py` — TOML/YAML/Markdown tables vs JSON (token counting, format selection) | 3 | — |
| P14-T2 | `minification.py` — Symbol/whitespace minification (AST-preserving, reversible) | 3 | P2-T13 (AST) |
| P14-T3 | `deduplication.py` — MinHash/LSH deduplication (dataset + context, near-dup detection) | 4 | datasketch |
| P14-T4 | `decontamination.py` — Benchmark leakage cleaning (n-gram overlap, split detection) | 3 | — |
| P14-T5 | `curriculum.py` — Curriculum learning: difficulty scoring, easy→hard scheduling | 4 | P3 (reasoning) |
| P14-T6 | `chat_template.py` — Model-specific chat templates (Jinja2, special tokens, tool calling format) | 3 | — |
| P14-T7 | `tokenizer_expansion.py` — Multimodal/code vocab expansion (BPE merge, special tokens) | 4 | tokenizers |
| P14-T8 | `counterfactual.py` — Synthetic edge-case augmentation (counterfactual, adversarial examples) | 4 | P13-T9 |

---

## 📋 Phase 15: Edge, Browser & Distributed Mesh AI

### 15.1 Local Inference
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P15-T1 | `webgpu_inference.py` — Transformers.js / WebLLM: WebGPU/WASM, model loading, streaming | 5 | Transformers.js, WebLLM |
| P15-T2 | `npu_providers.py` — ONNX Runtime (QNN, OpenVINO, CoreML), NPU execution providers | 5 | ONNX Runtime, OpenVINO |

### 15.2 Distributed & Federated
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P15-T3 | `split_computing.py` — Edge-Cloud split: early layers local, late layers cloud (activation compression) | 5 | P6 |
| P15-T4 | `federated_lora.py` — Federated fine-tuning: LoRA adapters, secure aggregation, hot-swapping | 6 | P7-T5, flower |
| P15-T5 | `api_gateway.py` — LiteLLM/OpenRouter: multi-provider, load balancing, key rotation, fallbacks | 4 | litellm |
| P15-T6 | `zdr_routing.py` — Zero-Data-Retention enforcement: provider contracts, audit, routing rules | 3 | P15-T5 |

---

---

## 📋 Phase 16: OS-Level Control & Laptop Integration

### 16.1 Shell & Process Management
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P16-T1 | `pty_shell.py` — Async PTY session: spawn, read/write, resize, signal, exit code (ptyprocess + asyncio) | 4 | — |
| P16-T2 | `daemon_manager.py` — Background daemon mgmt: start/stop/restart, pidfile, log rotation, systemd/user service install | 4 | P16-T1 |

### 16.2 Desktop & Window Control
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P16-T3 | `window_manager.py` — X11 (python-xlib), Wayland (wlr-protocols), Win32 (pywinauto), macOS (Quartz): focus, move, resize, list | 5 | Platform-specific |
| P16-T4 | `clipboard_monitor.py` — Read/write/history (pyperclip, wl-clipboard, clipboard): change detection, auto-sanitize | 3 | — |

### 16.3 System Integration
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P16-T5 | `notifications.py` — Native notifications (notify2/libnotify, pystray/rumps): actions, persistence, grouping | 3 | — |
| P16-T6 | `system_telemetry.py` — CPU/RAM/GPU/Battery/Thermal (psutil, gpustat, nvidia-ml-py): streaming + thresholds | 4 | psutil, gpustat |
| P16-T7 | `fs_watcher.py` — inotify/fsevents/Watchdog: recursive, filters, debounce, event struct (created/modified/deleted) | 3 | watchdog |
| P16-T8 | `audio_io.py` — Audio I/O (pyaudio/sounddevice): record, play, VAD; wake-word (pvporcupine) integration | 4 | pyaudio, pvporcupine |
| P16-T9 | `keyboard_macros.py` — Shortcut/macro injection: ydotool (Wayland uinput), xdotool (X11), pyautogui (cross-platform) | 4 | ydotool, xdotool |
| P16-T10 | `screen_capture.py` — mss (cross-platform): full/region capture, video recording (ffmpeg-python), overlay | 4 | mss, ffmpeg-python |
| P16-T11 | `network_tunnels.py` — Local network: port forwarding (socat), SSH tunnels (paramiko/sshtunnel), interface mgmt | 4 | paramiko, sshtunnel |
| P16-T12 | `dotfiles_env.py` — Dotfiles (git bare repo), env vars (python-dotenv), systemd service mgmt (systemd-python) | 3 | python-dotenv, systemd-python |

---

## 📋 Phase 17: Advanced Browser & Web Automation

### 17.1 Browser Control
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P17-T1 | `browser_profiles.py` — Persistent profiles (user-data-dir): headless/headful, cookie jar, extensions, prefs | 4 | Playwright |
| P17-T2 | `cdp_injection.py` — Chrome DevTools Protocol: Runtime.evaluate, Network.intercept, DOM mutation, Console | 5 | Playwright CDP |

### 17.2 DOM & Network
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P17-T3 | `dom_distillation.py` — Anti-bloat parsing: Accessibility tree → semantic HTML, shadow DOM pierce, iframe flatten | 4 | accessibility-tree, lxml |
| P17-T4 | `network_intercept.py` — Request/response interception: mock, modify, sniff XHR/Fetch/WebSocket (Playwright + mitmproxy) | 5 | Playwright, mitmproxy |

### 17.3 State & Parallelism
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P17-T5 | `storage_persistence.py` — Cookie/LocalStorage/SessionStorage: save/load, encrypt, per-origin isolation | 3 | Playwright |
| P17-T6 | `multi_tab_scraper.py` — Parallel tabs/contexts: semaphore, shared browser, resource pooling, error isolation | 4 | P17-T1 |

### 17.4 Visual & Anti-Bot
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P17-T7 | `visual_grounding.py` — OmniParser/Florence-2: clickable element detection, bbox + label overlay, action mapping | 6 | OmniParser, Florence-2 |
| P17-T8 | `captcha_simulation.py` — Human-like behavior: mouse curves (bezier), timing jitter, scroll patterns, fingerprint spoof | 5 | playwright-stealth |
| P17-T9 | `auto_form_fill.py` — Form detection → fill (credentials, addresses, files) → submit + download handling | 4 | P17-T3 |
| P17-T10 | `extension_bridge.py` — Browser extension (MV3): sidebar, content script, background, messaging (webext-bridge) | 5 | WebExtensions |

---

## 📋 Phase 18: Autonomous Agent Loops & Cognitive Features

### 18.1 Core Loops
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P18-T1 | `ooda_loop.py` — Observe-Orient-Decide-Act: sensor fusion → situation assessment → plan selection → execution monitor | 5 | P3, P5 |
| P18-T2 | `htn_planner.py` — Hierarchical Task Network: methods, operators, state variables, goal decomposition (SHOP2-style) | 6 | P2-T18 |

### 18.2 Resilience & Delegation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P18-T3 | `dynamic_replanner.py` — Self-healing: failure detection → root cause → alternative plan → resume (ReAct + Reflection) | 5 | P2-T10, P18-T1 |
| P18-T4 | `subagent_spawner.py` — Fork-join: task spec → spawn sub-agent (isolated context) → collect result → merge | 5 | P5, P20 (protocols) |

### 18.3 Background & Proactive
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P18-T5 | `async_task_queue.py` — Background queues: Redis/RQ/Celery, priority, retry, dead-letter, event-driven triggers | 4 | Redis, Celery |
| P18-T6 | `proactive_heartbeat.py` — Cron + condition: APScheduler, predicate eval (system state, external API), auto-execute | 4 | APScheduler |

### 18.4 Exploration & Synthesis
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P18-T7 | `curiosity_explorer.py` — Intrinsic motivation: novelty search (embedding distance), info gain, environment mapping | 5 | P10 (memory) |
| P18-T8 | `skill_synthesis.py` — Agent writes reusable scripts: code gen → test → persist → register in skill registry | 5 | P2-T1, P13-T1 (sandbox) |

### 18.5 Coordination & Escalation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P18-T9 | `blackboard.py` — Shared blackboard: Redis pub/sub, topics, TTL, structured messages (JSON Schema) | 4 | Redis |
| P18-T10 | `confidence_escalation.py` — Risk-tiered HITL: uncertainty quantification → auto/confirm/deny, audit trail | 4 | P2-T17 |

---

## 📋 Phase 19: Workflow Automation & App Integration

### 19.1 Event-Driven Pipelines
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P19-T1 | `webhook_listener.py` — FastAPI webhook server: signature verify, retry, DLQ, n8n/Activepieces/Temporal integration | 4 | FastAPI |
| P19-T2 | `local_ipc.py` — Unix sockets/named pipes/gRPC: service discovery, streaming, backpressure, auth | 4 | grpc, unix-sockets |

### 19.2 Document & Communication
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P19-T3 | `office_automation.py` — LibreOffice (headless convert), Pandoc (md↔docx↔pdf), PyMuPDF (extract, annotate, sign) | 5 | libreoffice, pandoc, pymupdf |
| P19-T4 | `email_calendar.py` — IMAP/SMTP (fetch, send, filter), Matrix (matrix-nio), Telegram Bot API (webhook/polling) | 5 | imaplib, matrix-nio, python-telegram-bot |

### 19.3 Dev & Infra Integration
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P19-T5 | `git_worktree_iso.py` — Isolated worktrees: create/switch/cleanup, branch per agent, merge strategy, conflict resolution | 4 | gitpython |
| P19-T6 | `ide_hooks.py` — VS Code (LSP/DAP), Neovim (LSP), Zed: diagnostics, refactor, code actions, inline completion | 5 | LSP, vscode-api |
| P19-T7 | `db_migration.py` — Alembic/Django migrations: generate, apply, rollback, seed data, version tracking | 4 | alembic |
| P19-T8 | `ci_cd_orchestrator.py` — GitHub Actions/GitLab CI: workflow dispatch, artifact, matrix, Docker Compose deploy | 4 | github-actions, docker-compose |

---

## 📋 Phase 20: Agent Protocols & Interoperability

### 20.1 Standard Protocols
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P20-T1 | `mcp_server.py` — MCP server impl: tools/resources/prompts, stdio/SSE, capability negotiation, versioning | 5 | P1-T1 |
| P20-T2 | `a2a_protocol.py` — A2A v1: agent card, task/message, push notification, discovery (well-known URI) | 5 | P20-T1 |
| P20-T3 | `acp_protocol.py` — ACP: agent cards, conversation, handoff, capability negotiation | 4 | P20-T2 |

### 20.2 Vendor & Observability
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P20-T4 | `openai_swarm.py` — OpenAI Swarm/Responses API: handoff, function calling, streaming, state | 4 | OpenAI SDK |
| P20-T5 | `otel_agents.py` — OTEL for agents: semantic conventions (gen_ai), span attributes, baggage, trace context | 4 | opentelemetry-python |
| P20-T6 | `wasi_sandbox.py` — WASI (wasmtime/wasmer): capability-based, component model, RPC via wit | 5 | wasmtime, wasmer |

---

## 📋 Phase 21: Endpoint, OS & Personal Data Protection

### 21.1 Workspace Isolation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P21-T1 | `cow_workspace.py` — OverlayFS CoW: lowerdir (ro base), upperdir (ephemeral), workdir, mount namespace | 5 | P28 (Btrfs) |
| P21-T2 | `path_allowlist.py` — Strict allowlist + blacklist (~/.ssh, ~/.gnupg, ~/.aws, browser profiles): deny-by-default | 3 | P21-T1 |

### 21.2 Secrets & Containers
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P21-T3 | `keyring_vault.py` — OS keyring (libsecret/GNOME Keyring/macOS Keychain/1Password CLI): get/set/delete, labels | 4 | keyring, secretstorage |
| P21-T4 | `env_scrubber.py` — Env var scrub: allowlist, secret injection (ephemeral tokens), process isolation | 3 | P21-T3 |
| P21-T5 | `rootless_containers.py` — Podman/Docker/bubblewrap: user namespace, rootless, no-new-privs, seccomp | 5 | P27 (MAC) |

### 21.3 System Hardening
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P21-T6 | `mac_profiles.py` — AppArmor/SELinux/macOS Seatbelt: profile gen, load, audit, confine agent processes | 5 | P27 (SELinux) |
| P21-T7 | `readonly_rootfs.py` — Read-only root: overlayfs upperdir, bind mounts, tmpfs for /tmp, /var/log | 4 | P21-T1 |
| P21-T8 | `egress_filter.py` — Outbound filter: mitmproxy (TLS intercept), eBPF (Cilium Tetragon), nftables allowlist | 6 | P30 (Network) |
| P21-T9 | `clipboard_guard.py` — Auto-clear (timer), sensitive paste block (regex: keys, tokens, PII), history sanitize | 3 | P16-T4 |
| P21-T10 | `screen_privacy.py` — Screenshot/screen-share mask: auto-blur sensitive windows (password mgr, keys), region detect | 5 | P16-T10, P29 (Wayland) |

---

## 📋 Phase 22: Prompt Injection, Context & Input Security

### 22.1 Separation & Marking
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P22-T1 | `instruction_data_sep.py` — Delimiters (XML, markdown), cryptographic boundaries (HMAC-signed sections) | 4 | — |
| P22-T2 | `spotlighting.py` — Datamarking: prefix untrusted data with ⚠️, embed source metadata, attention masking | 3 | P22-T1 |

### 22.2 Detection & Sanitization
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P22-T3 | `injection_classifier.py` — Multi-layer: Lakera Guard API, Prompt Guard (DeBERTa), custom ONNX ensemble | 5 | transformers, onnxruntime |
| P22-T4 | `indirect_sanitizer.py` — Web/email/PDF/README: extract → classify → sanitize (strip injections, preserve content) | 4 | P11-T3 (OCR), P17 (browser) |

### 22.3 Architecture & Canaries
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P22-T5 | `dual_llm_quarantine.py` — Privileged planner (no external input) ↔ Untrusted reader (sanitized, sandboxed) | 5 | P13-T4, P22-T3 |
| P22-T6 | `canary_tokens.py` — Honeytokens: unique strings in context, DNS/HTTP exfil detection, alert on trigger | 4 | P13-T8 |
| P22-T7 | `unicode_stripper.py` — Homoglyph/invisible char/Base64 payload strip: NFKC normalize, regex, entropy filter | 3 | — |
| P22-T8 | `context_integrity.py` — Merkle tree hashing: context window chunks → root hash, verify on each turn | 4 | — |

---

## 📋 Phase 23: RAG, Vector DB & Long-Term Memory Security

### 23.1 Access Control & Privacy
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P23-T1 | `rag_acl.py` — Document-level ACL + RBAC: OPA/Casbin policies, retrieval-time filtering, audit log | 5 | OPA, Casbin |
| P23-T2 | `pii_scrubber.py` — Presidio NER: detect/redact PII/SPI before embedding, custom recognizers, language support | 5 | microsoft-presidio |

### 23.2 Encryption & Defense
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P23-T3 | `encrypted_vectors.py` — At-rest encryption: SQLCipher (SQLite), LUKS (FS), age (files), per-tenant keys | 5 | SQLCipher, age |
| P23-T4 | `inversion_defense.py` — Embedding inversion defense: noise injection, dimension reduction, access control | 4 | — |
| P23-T5 | `poisoning_detection.py` — Anomaly detection: Isolation Forest (embedding space), quarantine suspicious docs | 4 | scikit-learn |

### 23.3 Isolation & Provenance
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P23-T6 | `tenant_isolation.py` — Cross-session: row-level security (PG), namespace (Qdrant), separate indices | 4 | P4 (RAG) |
| P23-T7 | `ephemeral_index.py` — Zero-disk: FAISS/HNSWlib in-memory, TTL, auto-evict, no persistence | 3 | FAISS, HNSWlib |
| P23-T8 | `provenance_signing.py` — KG source signing: COSE/DSSE, sigstore, verify on retrieval | 4 | sigstore |

---

## 📋 Phase 24: Tool Execution, MCP & Code Sandboxing Security

### 24.1 Hardware Sandboxing
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P24-T1 | `microvm_sandbox.py` — Firecracker/Kata/Cloud Hypervisor: microVM lifecycle, snapshot, virtio-fs, vsock | 6 | P27 (MAC), firecracker |
| P24-T2 | `gvisor_wasi.py` — gVisor (runsc) + WASI (wasmtime): syscall interception, capability caps, component model | 5 | gvisor, wasmtime |

### 24.2 Credentials & Risk
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P24-T3 | `scoped_oauth.py` — Per-tool OAuth 2.1: short-lived (5-15min), scoped (tool-specific), JIT issuance (Vault) | 5 | Vault, OAuth2 |
| P24-T4 | `risk_tiering.py` — Read-only (auto), Write (confirm), Delete/Network (HITL + audit), escalation path | 4 | P2-T17 |

### 24.3 Rollback & Validation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P24-T5 | `dry_run_rollback.py` — Diff preview (git diff / btrfs snap), simulate, confirm, rollback (ZFS/Btrfs/Git stash) | 5 | P28 (Btrfs) |
| P24-T6 | `ast_parser.py` — Command AST: parse shell (shlex), detect metachar injection ($(), ``, |, ;, &&, ||), block | 4 | P2-T13 (AST) |
| P24-T7 | `circuit_breaker.py` — Token bucket (rate), budget cap (cost), infinite-loop detector (step count, time) | 4 | — |
| P24-T8 | `mcp_signing.py` — Binary signing (cosign/sigstore), hash pinning (SHA256), rug-pull detection (manifest diff) | 4 | cosign, sigstore |

---

## 📋 Phase 25: Inference, Model Privacy & Network Security

### 25.1 Execution Modes
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P25-T1 | `air_gapped.py` — Offline-only switch: block all egress, local model registry, no telemetry | 3 | P21-T8 |
| P25-T2 | `zdr_enforcement.py` — ZDR contracts: provider allowlist, audit headers, reject non-compliant | 4 | P15-T6 |

### 25.2 Confidential Compute
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P25-T3 | `confidential_compute.py` — NVIDIA H100 TEE (CC), Intel TDX, AMD SEV-SNP: attestation, sealed storage | 6 | Hardware-specific |
| P25-T4 | `mtls_agents.py` — mTLS + cert pinning: SPIFFE/SPIRE, cert rotation, mutual auth between agents | 5 | SPIFFE, cert-manager |

### 25.3 Privacy & Integrity
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P25-T5 | `dp_sgd.py` — DP-SGD (Opacus/TF Privacy): noise multiplier, clipping, privacy accountant (RDP) | 5 | Opacus, TF Privacy |
| P25-T6 | `safetensors_only.py` — SafeTensors enforcement: reject .pt/.bin/.pkl, verify headers, no pickle load | 3 | safetensors |
| P25-T7 | `audit_logs.py` — Merkle tree logs: append-only, Trillian/Transparent, inclusion proofs, tamper-evident | 5 | Trillian |
| P25-T8 | `secret_scanner.py` — Gitleaks/TruffleHog on AI output: scan before exec/send, block/quarantine | 4 | gitleaks, trufflehog |

---

## 📋 Phase 26: AI Supply Chain, Governance & Compliance

### 26.1 BOM & Scanning
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P26-T1 | `ai_bom.py` — AI-BOM (SPDX/CycloneDX): model lineage (base → ft → merge), data provenance, licenses | 5 | SPDX, CycloneDX |
| P26-T2 | `supply_chain_scan.py` — Syft (SBOM), Grype (vulns), Trivy (config): skills, plugins, MCP repos | 4 | Syft, Grype, Trivy |

### 26.2 Red-Teaming & Drift
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P26-T3 | `red_teaming_auto.py` — Garak (prompt attacks), PyRIT (multi-turn, adversarial), custom suite, CI integration | 6 | P13-T9 |
| P26-T4 | `drift_detection.py` — Behavioral drift: Evidently/WhyLabs (data/model/concept drift), alert on anomaly | 4 | Evidently, WhyLabs |

### 26.3 Controls & Compliance
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P26-T5 | `kill_switch.py` — Panic button: hotkey → SIGKILL tree, systemd cgroup kill, network isolate, disk flush | 4 | P36-T1 |
| P26-T6 | `compliance_map.py` — OWASP Top 10 LLM / NIST AI RMF / ISO 42001: control mapping, evidence, report | 5 | — |

---

## 📋 Phase 27: Fedora MAC & Kernel-Level Isolation

### 27.1 SELinux
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P27-T1 | `selinux_policy.py` — Custom policy module: ai_agent_t domain, transitions, allow rules, audit2allow → semodule | 5 | policycoreutils, selinux-policy-devel |
| P27-T2 | `selinux_sandbox.py` — sandbox -X / sandbox_web_t / sandbox_net_t: launch confined, X11/Wayland/net access | 4 | sandbox command |

### 27.2 Systemd & LSM
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P27-T3 | `systemd_sandbox_units.py` — Ephemeral units: ProtectHome=tmpfs, ProtectSystem=strict, PrivateNetwork=yes, NoNewPrivileges=yes | 4 | systemd-run |
| P27-T4 | `bubblewrap_wrapper.py` — bwrap: --ro-bind, --dev-bind, --proc, --tmpfs, --unshare-all, --die-with-parent | 4 | bubblewrap |
| P27-T5 | `seccomp_profiles.py` — Seccomp-BPF: allowlist syscalls (read/write/open/close/mmap/brk/rt_sig*), deny rest | 5 | libseccomp |
| P27-T6 | `fapolicyd_rules.py` — fapolicyd: trust files (rpm/db), allowlist AI binaries/scripts, exec deny unknown | 4 | fapolicyd, fagenrules |
| P27-T7 | `landlock_sandbox.py` — Landlock LSM: ruleset (fs rw, net tcp), self-apply in child, inherit restrictions | 4 | python-landlock |
| P27-T8 | `systemd_slices.py` — Resource slices: CPUQuota=200%, MemoryMax=8G, IOWeight=100, pids.max=512 | 3 | systemd.resource-control |

---

## 📋 Phase 28: Fedora Btrfs, Storage & Snapshot Armor

### 28.1 Subvolumes & Snapshots
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P28-T1 | `btrfs_subvolumes.py` — Create @ai-workspace, @ai-models, @ai-cache: mount opts (compress=zstd, noatime, subvol=) | 4 | btrfs-progs |
| P28-T2 | `btrfs_snapshots.py` — Snapper config: timeline (hourly), pre/post (agent run), cleanup (number/space), read-only | 4 | snapper |

### 28.2 Cloning & Encryption
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P28-T3 | `reflink_cloning.py` — cp --reflink=always: instant project clone for trial mods, discard on failure | 3 | coreutils |
| P28-T4 | `fscrypt_encryption.py` — fscrypt: policy (AES-256-XTS), protect ~/.ssh, ~/.gnupg, agent secrets, auto-unlock | 4 | fscrypt, systemd-homed |

### 28.3 Workspace & Tuning
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P28-T5 | `overlayfs_workspace.py` — OverlayFS: lowerdir (ro base image), upperdir (ephemeral), workdir, merge on commit | 4 | P21-T1 |
| P28-T6 | `immutable_dotfiles.py` — chattr +i: ~/.bashrc, ~/.zshrc, ~/.ssh/config, ~/.config/*, verify on boot | 2 | chattr |
| P28-T7 | `zram_tuning.py` — zram-generator: zstd, memory_limit=50%, max_comp_streams=4; systemd-oomd: managed-oom | 4 | zram-generator, systemd-oomd |
| P28-T8 | `podman_quadlet.py` — Quadlet: ~/.config/containers/systemd/ai-agent.container, --read-only, --security-opt label=type:container_runtime_t | 4 | podman, quadlet |

---

## 📋 Phase 29: Fedora Wayland, PipeWire & Desktop Automation Security

### 29.1 Portals & Audio
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P29-T1 | `xdg_portals.py` — xdg-desktop-portal-gnome/kde: ScreenCast (picker), FileChooser (sandbox), global shortcuts | 4 | xdg-desktop-portal |
| P29-T2 | `pipewire_virtual_audio.py` — Virtual sink/source: pw-cli, wireplumber rules, agent voice ↔ app, no system mic leak | 4 | pipewire, wireplumber |

### 29.2 Input & Isolation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P29-T3 | `wayland_input_injection.py` — ydotool/wtype/dotool: uinput group, socket perms, seat isolation, no keylog | 4 | ydotool, wtype |
| P29-T4 | `kwin_gnome_isolation.py` — Window rules: KWin (kwriteconfig), GNOME (gsettings) — block password mgr, keyring windows | 3 | kwin, gsettings |
| P29-T5 | `wl_clipboard_sanitizer.py` — wl-clipboard: copy/paste hook, auto-wipe (30s), sanitize (regex), history limit | 3 | wl-clipboard |
| P29-T6 | `nested_compositor.py` — cage/gamescope/weston: nested Wayland session, agent GUI/browser isolated, no host access | 5 | cage, gamescope |

---

## 📋 Phase 30: Fedora Network, Firewalld & Tunnel Hardening

### 30.1 Firewall & Network Namespace
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P30-T1 | `firewalld_ai_zone.py` — Zone ai-sandbox: default drop, rich rules (allow DNS, NTP, specific API), runtime + permanent | 4 | firewalld |
| P30-T2 | `netns_isolation.py` — ip netns: create, veth pair, bridge/route, per-agent namespace, DNS per-ns | 5 | iproute2 |

### 30.2 Monitoring & Tunneling
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P30-T3 | `ebpf_monitoring.py` — bpfilter/Cilium Tetragon: trace execve, connect, dns, file open; alert on anomaly | 6 | bcc, bpftrace, Cilium |
| P30-T4 | `wireguard_split_tunnel.py` — WireGuard: nftables meta cgroup, only AI traffic via tunnel, kill-switch on disconnect | 5 | wireguard-tools, nftables |
| P30-T5 | `local_reverse_proxy.py` — mitmproxy/Squid: 127.0.0.1:8080, allowlist domains, TLS intercept (CA), log all | 5 | mitmproxy, squid |
| P30-T6 | `dns_sinkhole.py` — systemd-resolved: DoT (Cloudflare/Google), sinkhole (telemetry domains), per-ns config | 4 | systemd-resolved |
| P30-T7 | `ssh_tunnel_scoping.py` — SSH: ForwardAgent=no, cloudflared/Tailscale ephemeral, per-agent tunnel, auto-cleanup | 4 | cloudflared, tailscale |

---

## 📋 Phase 31: Fedora Hardware Acceleration, GPU/iGPU & Local Runtime Tuning

### 31.1 GPU Acceleration
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P31-T1 | `rocm_hip_vulkan.py` — ROCm/HIP + RADV: llama.cpp (HIPBLAS), Ollama (rocm), vLLM (rocm), mesa-vulkan-drivers | 5 | rocm, hip, mesa-vulkan-drivers |
| P31-T2 | `openvino_intel.py` — OpenVINO + Level Zero/SYCL: Core Ultra NPU, GPU plugin, model conversion (mo), async infer | 5 | openvino, intel-level-zero, oneapi |
| P31-T3 | `nvidia_cuda_podman.py` — RPM Fusion NVIDIA: nvidia-ctk CDI, rootless Podman --gpus=all, nvidia-container-runtime | 5 | nvidia-driver, nvidia-container-toolkit |

### 31.2 Power & Scheduling
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P31-T4 | `tuned_profiles.py` — tuned: ai-inference (performance, governor=performance), ai-idle (powersave), auto-switch | 4 | tuned, power-profiles-daemon |
| P31-T5 | `scheduling_priority.py` — gamemoderun/nice/ionice: infer=high, UI=realtime, background=idle, cgroup v2 | 3 | gamemode, schedtool |
| P31-T6 | `oom_prevention.py` — earlyoom/nohang: user-space OOM killer, VRAM/RAM pressure, notify before kill | 4 | earlyoom, nohang |
| P31-T7 | `sysctl_tuning.py` — vm.swappiness=10, vm.vfs_cache_pressure=50, kernel.shmmax=17179869184, net.core.somaxconn=4096 | 3 | sysctl.d |

---

## 📋 Phase 32: Fedora Identity, Secrets & Supply Chain Integrity

### 32.1 Secrets Management
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P32-T1 | `gnome_keyring_secrets.py` — secret-tool: lookup/store API keys (no .env), label=ai-agent, schema=org.freedesktop.Secret.Generic | 3 | libsecret, gnome-keyring |
| P32-T2 | `pass_gpg_yubikey.py` — pass + GPG (YubiKey touch): insert/generate/edit, destructive actions require touch confirmation | 4 | pass, gnupg2, ykman |
| P32-T3 | `age_sops_config.py` — age/sops: encrypt .env, config.yaml, keys.yaml; decrypt at runtime, git diff shows ciphertext | 4 | age, sops |

### 32.2 Integrity & Monitoring
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P32-T4 | `rpm_gpg_enforcement.py` — DNF: repo_gpgcheck=1, gpgkey=https://..., exclude=*, includepkgs=ai-*; rpm --import | 3 | rpm, dnf |
| P32-T5 | `auditd_rules.py` — auditctl: -w ~/.ssh -p rwxa -k ai_access, -w ~/.gnupg, -a always,exit -F arch=b64 -S openat -F dir=/etc -k ai_config | 4 | audit, auditctl |
| P32-T6 | `aide_integrity.py` — AIDE: /etc/aide.conf (R: p+i+n+u+g+s+m+c+sha512), daily check, report on change | 4 | aide |
| P32-T7 | `usbguard_policy.py` — USBGuard: allow-list (YubiKey, keyboard), block storage/HID by agent cgroup, daemon mode | 4 | usbguard |

---

## 📋 Phase 33: Hardware, Firmware & Physical Layer Security

### 33.1 TPM & Secure Boot
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P33-T1 | `tpm2_sealing.py` — clevis luks bind: tpm2 (pcr 0,7), auto-unlock on boot, unseal secret at runtime | 5 | tpm2-tools, clevis, clevis-luks |
| P33-T2 | `secure_boot_mok.py` — MOK: enroll key (mokutil), sign kernel modules (kmodsign), verify (mokutil --test-key) | 4 | mokutil, sbctl, kernel-devel |

### 33.2 Kernel & Hardware Lockdown
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P33-T3 | `kernel_lockdown.py` — lockdown=confidentiality: kernel cmdline, verify (/sys/kernel/security/lockdown), module signing enforce | 3 | kernel |
| P33-T4 | `thunderbolt_boltd.py` — boltd: policy (auto-authorize known, deny unknown), boltctl list/enroll/authorize, udev rules | 4 | boltd, boltctl |
| P33-T5 | `hw_kill_switches.py` — Camera/mic: hardware kill-switch (ThinkPad Fn+F4, Framework), PipeWire deny, v4l2loopback virtual | 4 | pipewire, v4l2loopback |
| P33-T6 | `uefi_bios_lock.py` — efibootmgr: boot order lock, admin password (vendor), fwupdmgr (capsule), secure boot keys | 4 | efibootmgr, fwupdmgr |

---

## 📋 Phase 34: MCP & Multi-Agent Protocol Deep Security

### 34.1 Tool & Deputy Defense
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P34-T1 | `mcp_tool_integrity.py` — SRI hash (sha384) on tool manifest, verify pre/post exec, in-toto layout (link, verify) | 5 | in-toto |
| P34-T2 | `confused_deputy.py` — Token binding: per-MCP-server token scope, context isolation (no cross-server leakage) | 4 | P20-T1 |

### 34.2 OAuth & Validation
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P34-T3 | `oauth_pkce_mcp.py` — OAuth 2.1 + PKCE: auth code flow, short-lived (15min), scope=tool-specific, refresh rotation | 5 | RFC 9396, RFC 7636 |
| P34-T4 | `jsonrpc_validation.py` — Strict schema (JSON Schema 2020-12), payload cap (1MB), rate limit, reject malformed | 4 | P1-T1 |

### 34.3 A2A Crypto
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P34-T5 | `a2a_crypto_signing.py` — Ed25519 keypair per agent, JWT (ES256), mutual TLS, message signing (JWS), replay protection | 5 | P20-T2, cryptography |

---

## 📋 Phase 35: Resilient Automation, Self-Healing & Disaster Recovery

### 35.1 Checkpointing & Caching
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P35-T1 | `durable_checkpointing.py` — SQLite WAL: per-task state (step, context, vars), auto-save every N steps, resume on restart | 5 | sqlite3 WAL |
| P35-T2 | `semantic_cache.py` — GPTCache/Redis: embed query, cosine sim > 0.95 → return cached, TTL, LRU eviction | 4 | GPTCache, Redis |

### 35.2 Quota & Power
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P35-T3 | `quota_orchestrator.py` — Multi-provider (litellm): priority, failover (local → cloud), budget tracking, alert on 80% | 5 | litellm |
| P35-T4 | `systemd_inhibit.py` — systemd-inhibit --what=sleep --who=ai-agent --why="long task": hold during exec, release on done | 3 | systemd-inhibit |

### 35.3 Watchdog & Backup
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P35-T5 | `dead_mans_switch.py` — Watchdog: systemd WatchdogSec=30, sd_notify(0, WATCHDOG=1) every 10s, on timeout → SIGKILL + rollback | 4 | systemd watchdog |
| P35-T6 | `immutable_backup.py` — restic/borg: repo (encrypted, append-only), backup daily, verify (check), prune (keep-last 30) | 5 | restic, borgbackup, rclone |

---

## 📋 Phase 36: Human-AI Ergonomics, Audit & Kill-Switch UX

### 36.1 Kill-Switch & HUD
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P36-T1 | `global_kill_switch.py` — Compositor hotkey (Wayland: wtype/ydotool + uinput; X11: xbindkeys): SIGKILL cgroup tree, instant | 4 | P16-T9, P29-T3 |
| P36-T2 | `desktop_hud.py` — Waybar/AGS/eww: module (agents running, tokens/min, net I/O, file ops, trust level), click → details | 5 | waybar, gtk4-layer-shell |

### 36.2 Ledger & Trust
| Task ID | Description | Est. Hours | Dependencies |
|---------|-------------|------------|--------------|
| P36-T3 | `crypto_ledger.py` — Daily digest: git diff --stat, command log (jq), network log (mitmproxy), merkle root, sigstore sign | 5 | sigstore, merkle |
| P36-T4 | `progressive_trust.py` — Levels: RO (read-only fs, no net), Sandbox (bwrap, allowlist), Supervised (HITL each write), Auto (full) | 4 | P21, P24, P2-T17 |

---

## 📊 Summary Statistics

| Phase | Tasks | Est. Total Hours |
|-------|-------|------------------|
| 1 | 34 | ~130h |
| 2 | 22 | ~85h |
| 3 | 19 | ~75h |
| 4 | 13 | ~55h |
| 5 | 12 | ~55h |
| 6 | 14 | ~65h |
| 7 | 15 | ~70h |
| 8 | 9 | ~40h |
| 9 | 7 | ~35h |
| 10 | 8 | ~35h |
| 11 | 8 | ~40h |
| 12 | 8 | ~35h |
| 13 | 9 | ~45h |
| 14 | 8 | ~28h |
| 15 | 6 | ~30h |
| 16 | 12 | ~48h |
| 17 | 10 | ~45h |
| 18 | 10 | ~48h |
| 19 | 8 | ~40h |
| 20 | 6 | ~27h |
| 21 | 10 | ~47h |
| 22 | 8 | ~32h |
| 23 | 8 | ~36h |
| 24 | 8 | ~37h |
| 25 | 8 | ~35h |
| 26 | 6 | ~28h |
| 27 | 8 | ~33h |
| 28 | 8 | ~29h |
| 29 | 6 | ~23h |
| 30 | 7 | ~33h |
| 31 | 7 | ~30h |
| 32 | 7 | ~27h |
| 33 | 6 | ~24h |
| 34 | 5 | ~23h |
| 35 | 6 | ~28h |
| 36 | 4 | ~18h |
| **Total** | **285** | **~1,350h** |

---

## 🎯 Sub-Agent Assignment Strategy

### Wave 1 (Foundation - Can Run in Parallel)
- **Agent A**: P1-T1 to P1-T5 (Core MCP Infrastructure)
- **Agent B**: P2-T1 to P2-T3 (Skill Registry)
- **Agent C**: P3-T1 to P3-T2 (Reasoning Base)
- **Agent D**: P20-T1 to P20-T3 (Protocols - needed early)

### Wave 2 (MCP Servers - Parallel per Server)
- **Agent E1**: P1-T6 to P1-T15 (Port Existing Tools)
- **Agent E2**: P1-T16 to P1-T20 (New Servers Priority 1)
- **Agent E3**: P1-T21 to P1-T25 (New Servers Priority 2)
- **Agent E4**: P1-T26 to P1-T34 (New Servers Priority 3)

### Wave 3 (Security Foundation - Sequential Dependencies)
- **Agent F**: P27-T1 to P27-T8 (Fedora MAC)
- **Agent G**: P28-T1 to P28-T8 (Fedora Btrfs)
- **Agent H**: P33-T1 to P33-T6 (Hardware Root of Trust)

### Wave 4 (Core AI Capabilities - Parallel Groups)
- **Group 1**: P3-T3 to P3-T19 (Reasoning Frameworks)
- **Group 2**: P4-T1 to P4-T13 (RAG Pipeline)
- **Group 3**: P5-T1 to P5-T12 (Orchestration)
- **Group 4**: P6-T1 to P6-T14 (Inference)
- **Group 5**: P7-T1 to P7-T15 (Fine-Tuning)

### Wave 5 (Security Layers - After Foundation)
- **Agent I**: P21-T1 to P21-T10 (Endpoint Protection)
- **Agent J**: P22-T1 to P22-T8 (Injection Security)
- **Agent K**: P23-T1 to P23-T8 (RAG Security)
- **Agent L**: P24-T1 to P24-T8 (Sandbox Security)
- **Agent M**: P25-T1 to P25-T8 (Inference Security)
- **Agent N**: P26-T1 to P26-T6 (Governance)

### Wave 6 (OS/Browser/Autonomous - Parallel)
- **Agent O**: P16-T1 to P16-T12 (OS Control)
- **Agent P**: P17-T1 to P17-T10 (Browser Automation)
- **Agent Q**: P18-T1 to P18-T10 (Autonomous Loops)
- **Agent R**: P19-T1 to P19-T8 (Workflows)

### Wave 7 (Fedora Specifics - Parallel)
- **Agent S**: P29-T1 to P29-T6 (Wayland/PipeWire)
- **Agent T**: P30-T1 to P30-T7 (Network/Firewall)
- **Agent U**: P31-T1 to P31-T7 (GPU/Runtime)
- **Agent V**: P32-T1 to P32-T7 (Identity/Secrets)

### Wave 8 (Protocol/Hardware Deep Security)
- **Agent W**: P34-T1 to P34-T5 (MCP Deep Security)
- **Agent X**: P35-T1 to P35-T6 (Self-Healing)
- **Agent Y**: P36-T1 to P36-T4 (Human Ergonomics)

### Wave 9 (Advanced Capabilities)
- **Agent Z1**: P8-T1 to P8-T9 (Evaluation/Guardrails)
- **Agent Z2**: P9-T1 to P9-T7 (Test-Time Compute)
- **Agent Z3**: P10-T1 to P10-T8 (Long-Term Memory)
- **Agent Z4**: P11-T1 to P11-T8 (Multimodal)
- **Agent Z5**: P12-T1 to P12-T8 (Tool Use/Computer Use)
- **Agent Z6**: P13-T1 to P13-T9 (Security/Red-Teaming)
- **Agent Z7**: P14-T1 to P14-T8 (Data Engineering)
- **Agent Z8**: P15-T1 to P15-T6 (Edge/Distributed)

---

*This task breakdown is designed for maximum parallelization with clear dependency ordering. Each task = one sub-agent work unit.*
# Implementability Filter: TASK_BREAKDOWN.md → Environment Reality

**Environment:** Linux (non-Fedora), user-space, no root, no special hardware (GPU/TPM/YubiKey), Python 3.10+

---

## ✅ FULLY IMPLEMENTABLE (Pure Python, no special deps)

| Phase | Tasks | Notes |
|-------|-------|-------|
| **1.1 Core Infrastructure** | P1-T1 to P1-T5 | Already partially done in swarm_mcp.py |
| **1.2 Port Existing Tools** | P1-T6 to P1-T15 | Already done (shell, git, db, websearch, http, vision, deploy, cron, watch, status) |
| **1.3 New MCP Priority 1** | P1-T16, P1-T17, P1-T18, P1-T19 | context7, sequential_thinking, filesystem_ripgrep, git_github |
| **1.4 New MCP Priority 2** | P1-T22, P1-T23, P1-T24 | search, database, vector (need API keys / libs) |
| **1.5 New MCP Priority 3** | P1-T31, P1-T32, P1-T34 | lsp, e2b_sandbox, security (Semgrep) |
| **2.1-2.8 Skills & Rules** | P2-T1 to P2-T22 | All pure Python |
| **3.1-3.7 Reasoning** | P3-T1 to P3-T19 | All pure Python |
| **4.1-4.4 RAG** | P4-T1 to P4-T13 | Need sentence-transformers, rank-bm25, etc. (pip installable) |
| **5.1-5.5 Orchestration** | P5-T1 to P5-T12 | All pure Python |
| **6.1-6.3 Inference** | P6-T1 to P6-T3 | Sampling, constrained decoding, penalty tuning |
| **7.1-7.5 Fine-tuning** | P7-T1 to P7-T3, P7-T13 to P7-T15 | Infrastructure, data, distillation, merging (no GPU needed for pipeline code) |
| **8.1-8.3 Eval/Guardrails** | P8-T1, P8-T4 to P8-T9 | Auto-evals, guardrails, semantic_cache, telemetry, ab_testing, eval_harness |
| **9.1-9.2 Test-Time** | P9-T1, P9-T4 to P9-T7 | Best-of-N, verifier-guided, recursive_refine, adaptive_compute, weighted_voting |
| **10.1-10.2 Memory** | P10-T1 to P10-T3, P10-T7 to P10-T8 | Episodic, semantic, procedural, decay, scratchpad |
| **11.1-11.2 Vision/Multimodal** | P11-T3, P11-T5 | OCR (Docling/Marker), multimodal_embed (ColPali/ColQwen) |
| **12.1-12.2 Tool Use** | P12-T1 to P12-T5 | Parallel tools, code_act, tool_rag, tool_minification, idempotency |
| **13.2-13.4 Security** | P13-T3, P13-T4, P13-T9 | Prompt injection, dual_llm, red_teaming |
| **14 Data Engineering** | P14-T1 to P14-T8 | All pure Python |
| **15.1-15.2 Edge/Distributed** | P15-T5, P15-T6 | api_gateway (litellm), zdr_routing |
| **18 Autonomous Loops** | P18-T1 to P18-T10 | All pure Python |
| **19 Workflows** | P19-T1 to P19-T4, P19-T6 to P19-T8 | Webhook, IPC, office_automation, email, git_worktree, ide_hooks, db_migration, ci_cd |
| **20 Protocols** | P20-T1 to P20-T6 | MCP, A2A, ACP, OpenAI Swarm, OTEL, WASI |
| **22 Prompt Injection** | P22-T1 to P22-T8 | All pure Python |
| **23 RAG Security** | P23-T1, P23-T2, P23-T4 to P23-T8 | ACL, PII, inversion_defense, poisoning_detection, tenant_isolation, ephemeral_index, provenance |
| **24 Sandbox Security** | P24-T4, P24-T6, P24-T7, P24-T8 | risk_tiering, ast_parser, circuit_breaker, mcp_signing |
| **25 Inference Security** | P25-T2, P25-T6, P25-T8 | zdr_enforcement, safetensors_only, secret_scanner |
| **26 Governance** | P26-T1, P26-T2, P26-T4 to P26-T6 | AI-BOM, supply_chain_scan, kill_switch, compliance_map |
| **34 MCP Deep Security** | P34-T1 to P34-T5 | Tool integrity, confused_deputy, oauth_pkce, jsonrpc_validation, a2a_crypto |
| **35 Self-Healing** | P35-T1 to P35-T4, P35-T6 | Checkpointing, semantic_cache, quota_orchestrator, systemd_inhibit, immutable_backup |
| **36 Ergonomics** | P36-T2, P36-T3, P36-T4 | desktop_hud, crypto_ledger, progressive_trust |

---

## ⚠️ PARTIALLY IMPLEMENTABLE (Need optional deps / mockable)

| Task | Blocker | Workaround |
|------|---------|------------|
| P1-T20 (playwright_mcp) | Playwright + browsers | Install playwright, use headless Chromium |
| P1-T21 (browserbase_firecrawl) | API keys | Mock/stub for structure |
| P1-T25 (memory_kg_mcp) | graphiti-core/zep | Install via pip |
| P1-T30 (figma_mcp) | Figma API token | Mock |
| P1-T33 (obsidian_gdrive) | API tokens | Mock |
| P4-T7 (graphrag) | graphiti-core/Neo4j | Install graphiti-core, use in-memory |
| P4-T8 (agentic_rag) | P3-T9 (react_engine) | Implement react_engine first |
| P4-T12 (prompt_cache) | Redis, vLLM | Use fakeredis, mock vLLM |
| P6-T4 to P6-T13 | vLLM, SGLang, xFormers, flash-attn, Megatron | Structure only, mock backends |
| P7-T4 to P7-T12 | TRL, PEFT, bitsandbytes, GPU | Pipeline code only, no training runs |
| P8-T2 (llm_judge) | LLM access | Use router |
| P8-T3 (code_sandbox) | E2B/Docker | Use subprocess with timeout |
| P11-T1 (som_prompting) | Florence-2, Grounding DINO | Structure only |
| P11-T2 (grounding_roi) | SAM, Grounding DINO | Structure only |
| P11-T4 (video_keyframe) | Video-LLaMA | Structure only |
| P11-T6 to P11-T8 | WebRTC, Whisper, Coqui, pyannote | Structure only |
| P12-T3 (tool_rag) | P4 (RAG) | Implement after RAG |
| P12-T6 (gui_grounding) | P11-T1, P11-T3, P16 | Structure only |
| P12-T7 (accessibility_tree) | AT-SPI, UI Automation | Linux: at-spi2-core installable |
| P13-T1 (microvm_sandbox) | Firecracker/Kata | Structure only, mock |
| P13-T2 (gvisor_wasi) | gVisor, wasmtime | Structure only |
| P15-T1 (webgpu_inference) | Transformers.js, WebLLM | Structure only |
| P15-T2 (npu_providers) | ONNX Runtime providers | Structure only |
| P15-T3 (split_computing) | P6 | Structure only |
| P15-T4 (federated_lora) | Flower, GPU | Structure only |
| P16-T1 to P16-T12 | ptyprocess, X11/Wayland/Win32/macOS, psutil, gpustat, watchdog, pyaudio, pvporcupine, ydotool, xdotool, mss, ffmpeg, paramiko | Installable via pip/apt; structure implementable |
| P17-T1 to P17-T10 | Playwright, mitmproxy, OmniParser, Florence-2, playwright-stealth, webext-bridge | Installable; structure implementable |
| P19-T5 (git_worktree_iso) | gitpython | pip installable |
| P21-T1 (cow_workspace) | OverlayFS, Btrfs | Mock structure |
| P21-T3 (keyring_vault) | keyring, libsecret | pip installable |
| P21-T5 (rootless_containers) | Podman/bubblewrap | Structure only |
| P21-T6 (mac_profiles) | AppArmor/SELinux/Seatbelt | Structure only |
| P21-T7 (readonly_rootfs) | OverlayFS | Mock |
| P21-T8 (egress_filter) | mitmproxy, eBPF, nftables | Structure only |
| P21-T10 (screen_privacy) | Wayland, P16-T10 | Structure only |
| P23-T3 (encrypted_vectors) | SQLCipher, LUKS, age | age pip installable |
| P23-T5 (poisoning_detection) | scikit-learn | pip installable |
| P23-T8 (provenance_signing) | sigstore | pip installable |
| P24-T1 (microvm_sandbox) | Firecracker | Structure only |
| P24-T2 (gvisor_wasi) | gVisor, wasmtime | Structure only |
| P24-T3 (scoped_oauth) | Vault | Structure only |
| P24-T5 (dry_run_rollback) | ZFS/Btrfs/Git | Git fallback works |
| P25-T1 (air_gapped) | P21-T8 | Structure only |
| P25-T3 (confidential_compute) | H100 TEE/TDX/SEV-SNP | Structure only |
| P25-T4 (mtls_agents) | SPIFFE/SPIRE | Structure only |
| P25-T5 (dp_sgd) | Opacus/TF Privacy | pip installable |
| P25-T7 (audit_logs) | Trillian | Structure only |
| P27-T1 to P27-T8 | SELinux, systemd, bubblewrap, seccomp, fapolicyd, landlock, systemd slices | Fedora-specific; structure only |
| P28-T1 to P28-T8 | Btrfs, snapper, fscrypt, zram, podman quadlet | Fedora/Btrfs-specific; structure only |
| P29-T1 to P29-T6 | xdg-desktop-portal, pipewire, ydotool, wtype, kwin, gsettings, wl-clipboard, cage/gamescope | Wayland/Fedora-specific; structure only |
| P30-T1 to P30-T7 | firewalld, ip netns, bpfilter/Cilium, wireguard, mitmproxy, systemd-resolved, cloudflared | Fedora-specific; structure only |
| P31-T1 to P31-T7 | ROCm/HIP, OpenVINO, NVIDIA, tuned, gamemode, earlyoom, sysctl | Hardware/Fedora-specific; structure only |
| P32-T1 to P32-T7 | gnome-keyring, pass/gpg/yubikey, age/sops, rpm, auditd, aide, usbguard | Fedora-specific; structure only |
| P33-T1 to P33-T6 | TPM2, MOK, kernel lockdown, boltd, hw kill switches, efibootmgr/fwupdmgr | Hardware-specific; structure only |

---

## ❌ NOT IMPLEMENTABLE (Hardware/OS/Root required)

| Phase | Tasks | Reason |
|-------|-------|--------|
| 21.1-21.3 | P21-T1 to P21-T10 | Root, Fedora, Btrfs, SELinux, TPM, hardware kill switches |
| 27 | P27-T1 to P27-T8 | Fedora SELinux, systemd, LSM, fapolicyd, landlock |
| 28 | P28-T1 to P28-T8 | Fedora Btrfs, snapper, fscrypt, zram, podman quadlet |
| 29 | P29-T1 to P29-T6 | Fedora Wayland, PipeWire, xdg-portals, kwin/gnome |
| 30 | P30-T1 to P30-T7 | Fedora firewalld, netns, eBPF, wireguard, systemd-resolved |
| 31 | P31-T1 to P31-T7 | ROCm, OpenVINO, NVIDIA drivers, tuned, gamemode, hardware |
| 32 | P32-T1 to P32-T7 | Fedora gnome-keyring, pass/yubikey, rpm, auditd, aide, usbguard |
| 33 | P33-T1 to P33-T6 | TPM2, Secure Boot, kernel lockdown, Thunderbolt, hardware switches, UEFI |

---

## 📋 IMPLEMENTATION PRIORITY ORDER (Waves)

### Wave 1: Foundation (Already mostly done)
- P1-T1 to P1-T5: Core MCP infrastructure ✅ (swarm_mcp.py exists)
- P1-T6 to P1-T15: Port existing tools ✅ (all in swarm_mcp.py)
- P20-T1 to P20-T3: Protocols (MCP, A2A, ACP) - needed early

### Wave 2: New MCP Servers (Priority 1 & 2)
- P1-T16: context7_mcp.py
- P1-T17: sequential_thinking_mcp.py
- P1-T18: filesystem_ripgrep_mcp.py
- P1-T19: git_github_mcp.py
- P1-T20: playwright_mcp.py (install playwright)
- P1-T22: search_mcp.py
- P1-T23: database_mcp.py
- P1-T24: vector_mcp.py
- P1-T25: memory_kg_mcp.py

### Wave 3: Core AI Capabilities (Parallel)
- Phase 2: Skills & Custom Rules (P2-T1 to P2-T22)
- Phase 3: Reasoning Frameworks (P3-T1 to P3-T19)
- Phase 4: RAG Pipeline (P4-T1 to P4-T13)
- Phase 5: Multi-Agent Orchestration (P5-T1 to P5-T12)
- Phase 6: Inference Engine (P6-T1 to P6-T3 only - structure)
- Phase 7: Fine-Tuning Pipeline (P7-T1 to P7-T3, P7-T13 to P7-T15 - structure)

### Wave 4: Evaluation & Security
- Phase 8: Evaluation, Guardrails (P8-T1, P8-T4 to P8-T9)
- Phase 9: Test-Time Compute (P9-T1, P9-T4 to P9-T7)
- Phase 10: Long-Term Memory (P10-T1 to P10-T3, P10-T7 to P10-T8)
- Phase 13: Security/Red-Teaming (P13-T3, P13-T4, P13-T9)
- Phase 22: Prompt Injection (P22-T1 to P22-T8)
- Phase 23: RAG Security (P23-T1, P23-T2, P23-T4 to P23-T8)
- Phase 24: Sandbox Security (P24-T4, P24-T6, P24-T7, P24-T8)
- Phase 26: Governance (P26-T1, P26-T2, P26-T4 to P26-T6)
- Phase 34: MCP Deep Security (P34-T1 to P34-T5)
- Phase 35: Self-Healing (P35-T1 to P35-T4, P35-T6)

### Wave 5: Advanced Features
- Phase 11: Multimodal (P11-T3, P11-T5)
- Phase 12: Tool Use (P12-T1 to P12-T5)
- Phase 14: Data Engineering (P14-T1 to P14-T8)
- Phase 15: Edge/Distributed (P15-T5, P15-T6)
- Phase 16: OS Control (P16-T1 to P16-T12 - structure + installable deps)
- Phase 17: Browser Automation (P17-T1 to P17-T10 - structure + installable deps)
- Phase 18: Autonomous Loops (P18-T1 to P18-T10)
- Phase 19: Workflows (P19-T1 to P19-T8)
- Phase 20: Protocols (P20-T4 to P20-T6)
- Phase 36: Ergonomics (P36-T2 to P36-T4)

---

## 🎯 STARTING POINT: Wave 1 + Wave 2 MCP Servers

**Immediate next steps:**
1. Create `mcp_server_base.py` (P1-T1) - abstract base class
2. Create `mcp_registry.py` (P1-T2) - server discovery
3. Create `mcp_gateway.py` (P1-T3) - unified entry point
4. Create `mcp_config.yaml` (P1-T4) - declarative config
5. Update `swarm_mcp.py` (P1-T5) - dynamic MCP loader
6. Create Priority 1 MCP servers (P1-T16 to P1-T20)
7. Create Priority 2 MCP servers (P1-T22 to P1-T25)
8. Start Phase 2: Skill Registry (P2-T1 to P2-T3)
9. Start Phase 3: Reasoning Base (P3-T1 to P3-T2)

---

## 📝 SUB-AGENT DELEGATION PLAN

Each wave → spawn sub-agents for parallel execution:

**Wave 1 Sub-agents:**
- Agent A: P1-T1 to P1-T5 (Core MCP Infrastructure)
- Agent B: P2-T1 to P2-T3 (Skill Registry)
- Agent C: P3-T1 to P3-T2 (Reasoning Base)
- Agent D: P20-T1 to P20-T3 (Protocols)

**Wave 2 Sub-agents:**
- Agent E1: P1-T16 to P1-T17 (context7, sequential_thinking)
- Agent E2: P1-T18 to P1-T19 (filesystem_ripgrep, git_github)
- Agent E3: P1-T20 (playwright_mcp)
- Agent E4: P1-T22 to P1-T23 (search, database)
- Agent E5: P1-T24 to P1-T25 (vector, memory_kg)

Then continue with Wave 3 in parallel groups...
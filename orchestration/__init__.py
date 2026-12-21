"""
Phase 5 Multi-Agent Orchestration Package

This package provides 12 orchestration patterns for multi-agent systems:
- P5-T1: model_router.py - Semantic + complexity routing
- P5-T2: cascade_router.py - Cascade routing with escalation
- P5-T3: map_reduce.py - Map-Reduce parallel processing
- P5-T4: speculative_exec.py - Speculative execution
- P5-T5: adversarial_debate.py - Generator-Critic debate
- P5-T6: ensemble_voting.py - Blind ensemble + LLM-as-Judge
- P5-T7: hierarchical_supervisor.py - Supervisor-Worker pattern
- P5-T8: state_machine.py - Cyclic graph workflow
- P5-T9: swarm_handoff.py - Decentralized swarm handoff
- P5-T10: pal_executor.py - Program-Aided Language
- P5-T11: moa.py - Mixture-of-Agents
- P5-T12: orchestrator.py - Unified coordinator
"""

from .model_router import ModelRouter, ModelCapability, RouteDecision, TaskComplexity, ModelSize
from .cascade_router import CascadeRouter, CascadeStep, CascadeStrategy, EscalationReason
from .map_reduce import MapReduce, Partition, MapResult, ReduceResult, Partitioner, ListPartitioner, TextPartitioner
from .speculative_exec import SpeculativeExecutor, Speculation, SpeculationStatus
from .adversarial_debate import AdversarialDebate, DebateRound, AgentRole, DebatePhase
from .ensemble_voting import EnsembleVoting, Vote, VotingMethod, AgentProfile
from .hierarchical_supervisor import HierarchicalSupervisor, WorkerState, SupervisorPlan, SupervisorPhase, Worker, SubTask
from .state_machine import StateMachine, State, Transition, Checkpoint, NodeType, EdgeType, ExecutionResult
from .swarm_handoff import SwarmHandoff, AgentCapability, HandoffContext, HandoffStatus, AgentStatus
from .pal_executor import PALExecutor, CodeExecution, SandboxConfig, ExecutionStatus
from .moa import MixtureOfAgents, MoALayer, ProposerResult, AggregatorResult, AgentConfig, MoAAgentRole
from .orchestrator import Orchestrator, PatternType, ResourceAllocation, ResourceType, TaskRequest, TaskResult

__all__ = [
    "ModelRouter",
    "ModelCapability",
    "RouteDecision",
    "TaskComplexity",
    "ModelSize",
    "CascadeRouter",
    "CascadeStep",
    "CascadeStrategy",
    "EscalationReason",
    "MapReduce",
    "Partition",
    "MapResult",
    "ReduceResult",
    "Partitioner",
    "ListPartitioner",
    "TextPartitioner",
    "SpeculativeExecutor",
    "Speculation",
    "SpeculationStatus",
    "AdversarialDebate",
    "DebateRound",
    "AgentRole",
    "DebatePhase",
    "EnsembleVoting",
    "Vote",
    "VotingMethod",
    "AgentProfile",
    "HierarchicalSupervisor",
    "WorkerState",
    "SupervisorPlan",
    "SupervisorPhase",
    "Worker",
    "SubTask",
    "StateMachine",
    "State",
    "Transition",
    "Checkpoint",
    "NodeType",
    "EdgeType",
    "ExecutionResult",
    "SwarmHandoff",
    "AgentCapability",
    "HandoffContext",
    "HandoffStatus",
    "AgentStatus",
    "PALExecutor",
    "CodeExecution",
    "SandboxConfig",
    "ExecutionStatus",
    "MixtureOfAgents",
    "MoALayer",
    "ProposerResult",
    "AggregatorResult",
    "AgentConfig",
    "MoAAgentRole",
    "Orchestrator",
    "PatternType",
    "ResourceAllocation",
    "ResourceType",
    "TaskRequest",
    "TaskResult",
]

__version__ = "5.0.0"
"""
Phase 18: Autonomous Agent Loops & Cognitive Features

This package provides autonomous agent capabilities including:
- OODA Loop for continuous decision making
- HTN Planner for hierarchical task planning
- Dynamic Replanner for self-healing recovery
- Subagent Spawner for fork-join parallelism
- Async Task Queue for background processing
- Proactive Heartbeat for scheduled/conditional execution
- Curiosity Explorer for intrinsic motivation
- Skill Synthesizer for agent-written skills
- Blackboard for shared agent communication
- Confidence Escalation for risk-tiered HITL
"""

from typing import Any, Callable, Dict, List, Optional  # perbaikan pre-existing: dipakai sebelum import lama di bawah

from .ooda_loop import (
    OODALoop,
    LoopPhase,
    Sensor,
    Orienter,
    Planner,
    Executor,
    SensorReading,
    Situation,
    Plan,
    ExecutionResult,
    OODACycleResult,
    SimpleSensor,
    LLMOrienter,
    SimplePlanner,
    SimpleExecutor,
    create_default_ooda_loop,
)

from .htn_planner import (
    HTNPlanner,
    State,
    Task,
    TaskType,
    Operator,
    Method,
    Plan,
    ExecutionResult,
    HTNBuilder,
    create_block_world_planner,
)

from .dynamic_replanner import (
    DynamicReplanner,
    ReActReplanner,
    Failure,
    FailureType,
    RecoveryStrategy,
    RecoveryAction,
    ReplanResult,
    RootCauseAnalyzer,
    RecoveryPlanner,
    SimpleRootCauseAnalyzer,
    HeuristicRecoveryPlanner,
    LLMRootCauseAnalyzer,
    LLMRRecoveryPlanner,
    create_default_replanner,
)

from .subagent_spawner import (
    SubagentSpawner,
    TaskSpec,
    SubagentResult,
    SubagentFuture,
    SubagentStatus,
    SubagentExecutor,
    InProcessExecutor,
    ProcessExecutor,
    OrchestratorIntegration,
    create_spawner,
)

from .async_task_queue import (
    AsyncTaskQueue,
    Task,
    TaskStatus,
    TaskPriority,
    QueueStats,
    QueueBackend,
    InMemoryBackend,
    RedisBackend,
    create_queue,
)

from .proactive_heartbeat import (
    ProactiveHeartbeat,
    TriggerType,
    TaskStatus as HeartbeatTaskStatus,
    ProactiveTask,
    Predicate,
    ExecutionResult as HeartbeatExecutionResult,
    ConditionEvaluator,
    SimpleConditionEvaluator,
    LLMConditionEvaluator,
    SystemPredicates,
    create_heartbeat,
)

from .curiosity_explorer import (
    CuriosityExplorer,
    MemoryIntegratedExplorer,
    ExplorationStrategy,
    Observation,
    ExplorationAction,
    EnvironmentMap,
    EmbeddingProvider,
    HashEmbeddingProvider,
    LLMaaSEmbeddingProvider,
    create_explorer,
)

from .skill_synthesis import (
    SkillSynthesizer,
    SkillGoal,
    SynthesizedSkill,
    SkillStatus,
    CodeGenerator,
    LLMCodeGenerator,
    SkillTester,
    DefaultSkillTester,
    SkillValidator,
    DefaultSkillValidator,
    create_synthesizer,
)

from .blackboard import (
    Blackboard,
    BlackboardMessage,
    MessagePriority,
    TopicSchema,
    BlackboardBackend,
    InMemoryBackend as BlackboardInMemoryBackend,
    RedisBackend as BlackboardRedisBackend,
    create_blackboard,
)

from .confidence_escalation import (
    ConfidenceEscalation,
    HITLIntegration,
    RiskTier,
    DecisionType,
    ActionContext,
    UncertaintyEstimate,
    EscalationDecision,
    EscalationRecord,
    UncertaintyQuantifier,
    HeuristicUncertaintyQuantifier,
    LLMUncertaintyQuantifier,
    create_confidence_escalation,
)

__version__ = "18.0.0"

__all__ = [
    # OODA Loop
    "OODALoop",
    "LoopPhase",
    "Sensor",
    "Orienter",
    "Planner",
    "Executor",
    "SensorReading",
    "Situation",
    "Plan",
    "ExecutionResult",
    "OODACycleResult",
    "SimpleSensor",
    "LLMOrienter",
    "SimplePlanner",
    "SimpleExecutor",
    "create_default_ooda_loop",
    
    # HTN Planner
    "HTNPlanner",
    "State",
    "Task",
    "TaskType",
    "Operator",
    "Method",
    "Plan as HTNPlan",
    "ExecutionResult as HTNExecutionResult",
    "HTNBuilder",
    "create_block_world_planner",
    
    # Dynamic Replanner
    "DynamicReplanner",
    "ReActReplanner",
    "Failure",
    "FailureType",
    "RecoveryStrategy",
    "RecoveryAction",
    "ReplanResult",
    "RootCauseAnalyzer",
    "RecoveryPlanner",
    "SimpleRootCauseAnalyzer",
    "HeuristicRecoveryPlanner",
    "LLMRootCauseAnalyzer",
    "LLMRRecoveryPlanner",
    "create_default_replanner",
    
    # Subagent Spawner
    "SubagentSpawner",
    "TaskSpec",
    "SubagentResult",
    "SubagentFuture",
    "SubagentStatus",
    "SubagentExecutor",
    "InProcessExecutor",
    "ProcessExecutor",
    "OrchestratorIntegration",
    "create_spawner",
    
    # Async Task Queue
    "AsyncTaskQueue",
    "Task",
    "TaskStatus",
    "TaskPriority",
    "QueueStats",
    "QueueBackend",
    "InMemoryBackend",
    "RedisBackend",
    "create_queue",
    
    # Proactive Heartbeat
    "ProactiveHeartbeat",
    "TriggerType",
    "TaskStatus as HeartbeatTaskStatus",
    "ProactiveTask",
    "Predicate",
    "ExecutionResult as HeartbeatExecutionResult",
    "ConditionEvaluator",
    "SimpleConditionEvaluator",
    "LLMConditionEvaluator",
    "SystemPredicates",
    "create_heartbeat",
    
    # Curiosity Explorer
    "CuriosityExplorer",
    "MemoryIntegratedExplorer",
    "ExplorationStrategy",
    "Observation",
    "ExplorationAction",
    "EnvironmentMap",
    "EmbeddingProvider",
    "HashEmbeddingProvider",
    "LLMaaSEmbeddingProvider",
    "create_explorer",
    
    # Skill Synthesis
    "SkillSynthesizer",
    "SkillGoal",
    "SynthesizedSkill",
    "SkillStatus",
    "CodeGenerator",
    "LLMCodeGenerator",
    "SkillTester",
    "DefaultSkillTester",
    "SkillValidator",
    "DefaultSkillValidator",
    "create_synthesizer",
    
    # Blackboard
    "Blackboard",
    "BlackboardMessage",
    "MessagePriority",
    "TopicSchema",
    "BlackboardBackend",
    "InMemoryBackend as BlackboardInMemoryBackend",
    "RedisBackend as BlackboardRedisBackend",
    "create_blackboard",
    
    # Confidence Escalation
    "ConfidenceEscalation",
    "HITLIntegration",
    "RiskTier",
    "DecisionType",
    "ActionContext",
    "UncertaintyEstimate",
    "EscalationDecision",
    "EscalationRecord",
    "UncertaintyQuantifier",
    "HeuristicUncertaintyQuantifier",
    "LLMUncertaintyQuantifier",
    "create_confidence_escalation",
]

# Convenience function to create all components at once
def create_autonomous_suite(
    llm_callable: Optional[Callable[[str], str]] = None,
    skill_registry: Optional[Any] = None,
    hitl_checkpoints: Optional[Any] = None,
    memory_bank: Optional[Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Create a complete autonomous agent suite with all components.
    
    Returns:
        Dict with all initialized components
    """
    from .ooda_loop import create_default_ooda_loop
    from .htn_planner import HTNPlanner
    from .dynamic_replanner import create_default_replanner
    from .subagent_spawner import create_spawner
    from .async_task_queue import create_queue
    from .proactive_heartbeat import create_heartbeat
    from .curiosity_explorer import create_explorer
    from .skill_synthesis import create_synthesizer
    from .blackboard import create_blackboard
    from .confidence_escalation import create_confidence_escalation
    
    return {
        "ooda_loop": create_default_ooda_loop(llm_callable, **kwargs.get("ooda", {})),
        "htn_planner": HTNPlanner(**kwargs.get("htn", {})),
        "replanner": create_default_replanner(llm_callable, **kwargs.get("replanner", {})),
        "subagent_spawner": None,  # Requires task handler
        "task_queue": create_queue(**kwargs.get("queue", {})),
        "heartbeat": create_heartbeat(**kwargs.get("heartbeat", {})),
        "explorer": create_explorer(**kwargs.get("explorer", {})),
        "skill_synthesizer": create_synthesizer(llm_callable, skill_registry, **kwargs.get("skill", {})) if llm_callable else None,
        "blackboard": create_blackboard(**kwargs.get("blackboard", {})),
        "confidence_escalation": create_confidence_escalation(llm_callable, hitl_checkpoints, **kwargs.get("confidence", {})),
    }


# Type hints for external dependencies
try:
    from typing import Callable, Optional, Any, Dict
except ImportError:
    pass
"""
KiloSwarm Automation - Main Entry Point

Integrates all automation components:
- Tool Registry
- Auto Planner
- Auto Executor
- Agent Memory
- Budget Manager
- Observability
- MCP Auto-Discovery
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union

from .config import AutomationConfig, get_config
from .registry import (
    ToolRegistry, get_registry, ToolSource, ToolCapability,
    LocalProvider, MCPProvider, SkillsProvider, ReasoningProvider,
    RAGProvider, OrchestrationProvider
)
from .memory import AgentMemory, get_memory, ExecutionRecord
from .budget import BudgetManager, get_budget_manager, BudgetType
from .observability import Observability, get_observability, EventType
from .planner import AutoPlanner, get_planner, ExecutionPlan, PlanningContext, PlanningStrategy
from .executor import AutoExecutor, get_executor, ExecutionResult, StepResult, ExecutionContext
from .mcp_auto import MCPAutoDiscovery, get_mcp_auto

logger = logging.getLogger(__name__)


@dataclass
class SystemStatus:
    """Overall system status."""
    automation_id: str
    status: str  # initializing, ready, running, error, shutdown
    components: Dict[str, str]  # component -> status
    active_executions: int
    total_executions: int
    uptime_seconds: float
    resource_usage: Dict[str, Any]
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


@dataclass
class AutomationMetrics:
    """Automation system metrics."""
    total_goals: int = 0
    successful_goals: int = 0
    failed_goals: int = 0
    total_steps_executed: int = 0
    total_tokens_used: int = 0
    total_cost: float = 0.0
    avg_execution_time: float = 0.0
    tools_used: Dict[str, int] = field(default_factory=dict)


class KiloSwarmAutomation:
    """
    Main automation orchestration class.
    
    Provides high-level API for achieving goals with full
    planning, execution, monitoring, and learning capabilities.
    """
    
    def __init__(self, config: Optional[AutomationConfig] = None):
        self.config = config or get_config()
        self.automation_id = str(uuid.uuid4())[:12]
        self.start_time = datetime.now().timestamp()
        
        # Initialize components
        self._init_components()
        
        # Execution tracking
        self._active_executions: Dict[str, ExecutionContext] = {}
        self._execution_history: List[ExecutionResult] = []
        self._metrics = AutomationMetrics()
        self._initialized = False
        
        # Callbacks
        self._goal_callbacks: List[Callable[[str, ExecutionResult], None]] = []
        self._step_callbacks: List[Callable[[StepResult], None]] = []
        
        logger.info(f"KiloSwarmAutomation initialized: {self.automation_id}")
    
    def _init_components(self) -> None:
        """Initialize all automation components."""
        # Tool Registry (core)
        self.registry = get_registry(self.config)
        
        # Register tool providers
        self._register_tool_providers()
        
        # Budget Manager
        self.budget = get_budget_manager(self.config)
        
        # Memory
        self.memory = get_memory(self.config)
        
        # Observability
        self.observability = get_observability(self.config)
        
        # Planner
        self.planner = get_planner(
            self.registry,
            memory=self.memory,
            config=self.config
        )
        
        # Executor
        self.executor = get_executor(
            self.registry,
            planner=self.planner,
            budget_manager=self.budget,
            memory=self.memory,
            observability=self.observability,
            config=self.config
        )
        
        # MCP Auto-Discovery
        self.mcp = get_mcp_auto(self.registry, self.config)
        
        # Set up cross-component callbacks
        self._setup_callbacks()
    
    def _register_tool_providers(self) -> None:
        """Register tool providers for auto-discovery."""
        # Local tools provider
        self.registry.register_provider("local", LocalProvider())
        
        # Try to register MCP provider
        try:
            from ..mcp_registry import get_registry as get_mcp_registry
            mcp_registry = get_mcp_registry()
            self.registry.register_provider("mcp", MCPProvider(mcp_registry))
        except Exception:
            pass
        
        # Try to register Skills provider
        try:
            from ..skill_registry import get_registry as get_skill_registry
            skill_registry = get_skill_registry()
            self.registry.register_provider("skills", SkillsProvider(skill_registry))
        except Exception:
            pass
        
        # Try to register Reasoning provider
        try:
            from ..reasoning_engine import EngineRegistry
            engine_registry = EngineRegistry
            self.registry.register_provider("reasoning", ReasoningProvider(engine_registry))
        except Exception:
            pass
        
        # Try to register RAG provider
        try:
            from ..rag.rag_pipeline import RAGPipeline
            rag_pipeline = RAGPipeline()
            self.registry.register_provider("rag", RAGProvider(rag_pipeline))
        except Exception:
            pass
        
        # Try to register Orchestration provider
        try:
            from ..orchestration.orchestrator import Orchestrator
            orchestrator = Orchestrator()
            self.registry.register_provider("orchestration", OrchestrationProvider(orchestrator))
        except Exception:
            pass
    
    def _setup_callbacks(self) -> None:
        """Set up cross-component callbacks."""
        # Budget alerts -> Observability
        self.budget.register_alert_callback(
            lambda usage: self.observability.record_event(
                EventType.BUDGET_ALERT,
                data=usage.__dict__
            )
        )
        
        self.budget.register_pause_callback(
            lambda usage: self.observability.record_event(
                EventType.BUDGET_PAUSED,
                data=usage.__dict__
            )
        )
        
        # Executor progress -> Observability
        self.executor.add_progress_callback(
            lambda result: self.observability.log_tool_result(
                result.tool, result.output, result.duration_ms, result.success
            )
        )
        
        # Memory skill effectiveness updates
        # (handled internally)
    
    async def initialize(self) -> None:
        """Initialize all async components."""
        logger.info("Initializing automation components...")
        
        # Discover tools
        await self.registry.discover_all()
        
        # Start MCP servers
        await self.mcp.start_all()
        await self.mcp.start_health_monitoring()
        
        # Start budget monitoring
        self.budget.start()
        
        # Start observability
        self.observability.start()
        
        logger.info("Automation initialization complete")
    
    async def shutdown(self) -> None:
        """Graceful shutdown of all components."""
        logger.info("Shutting down automation...")
        
        # Cancel active executions
        for exec_id, context in self._active_executions.items():
            logger.info(f"Cancelling execution: {exec_id}")
        
        # Shutdown components
        await self.mcp.shutdown()
        self.budget.stop()
        self.observability.stop()
        
        # Save memory
        self.memory.close()
        
        logger.info("Automation shutdown complete")
    
    # ==================== Main API ====================
    
    async def achieve(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        strategy: Optional[PlanningStrategy] = None,
        progress_callback: Optional[Callable[[StepResult], None]] = None
    ) -> ExecutionResult:
        """
        Achieve a goal end-to-end: plan, execute, learn.
        
        Args:
            goal: Natural language goal description
            context: Optional context (files, constraints, preferences)
            strategy: Planning strategy to use
            progress_callback: Optional callback for step progress
        
        Returns:
            ExecutionResult with full execution details
        """
        execution_id = str(uuid.uuid4())[:8]
        start_time = datetime.now().timestamp()
        
        logger.info(f"[{execution_id}] Starting goal: {goal[:80]}")
        
        # Auto-initialize on first use
        if not self._initialized:
            await self.initialize()
            self._initialized = True
        
        # Track active execution
        self._active_executions[execution_id] = ExecutionContext(
            plan_id="", goal=goal
        )
        
        try:
            # Build planning context
            plan_context = self._build_planning_context(goal, context or {})
            
            # Check budget before planning
            if not self._check_budget_for_goal(goal):
                raise RuntimeError("Insufficient budget for goal")
            
            # Create plan
            plan = self.planner.create_plan(goal, plan_context, strategy)
            
            # Validate plan
            if not plan.is_valid:
                raise RuntimeError(f"Plan validation failed: {plan.validation_errors}")
            
            # Update context with plan
            exec_context = self._active_executions[execution_id]
            exec_context.plan_id = plan.id
            
            # Log plan
            if self.observability:
                self.observability.log_plan(plan.id, plan.to_dict(), EventType.PLAN_CREATED)
            
            # Execute plan
            result_context = await self.executor.execute(
                plan,
                exec_context,
                progress_callback
            )
            
            # Build result
            step_results = list(result_context.step_results.values())
            success = all(r.success for r in step_results)
            
            result = ExecutionResult(
                plan_id=plan.id,
                goal=goal,
                success=success,
                step_results=step_results,
                total_tokens=result_context.total_tokens,
                total_cost=result_context.total_cost,
                duration_seconds=datetime.now().timestamp() - start_time,
                checkpoints=result_context.checkpoints,
                metadata={
                    "execution_id": execution_id,
                    "strategy": strategy.value if strategy else "default"
                }
            )
            
            # Record in history
            self._execution_history.append(result)
            self._update_metrics(result)
            
            # Remember in memory
            self.memory.remember(
                goal=goal,
                plan=plan.to_dict(),
                result={
                    "step_results": [r.__dict__ for r in step_results],
                    "total_tokens": result.total_tokens,
                    "total_cost": result.total_cost,
                    "duration_seconds": result.duration_seconds,
                    "success": success
                },
                success=success
            )
            
            # Update skill effectiveness
            for step_result in step_results:
                self.memory.update_skill_effectiveness(
                    step_result.tool,
                    step_result.success,
                    step_result.tokens_used,
                    step_result.cost,
                    step_result.duration_ms
                )
            
            # Trigger goal callbacks
            for cb in self._goal_callbacks:
                try:
                    cb(goal, result)
                except Exception as e:
                    logger.error(f"Goal callback error: {e}")
            
            logger.info(f"[{execution_id}] Goal {'completed' if success else 'failed'}: {goal[:80]}")
            
            return result
            
        except Exception as e:
            logger.error(f"[{execution_id}] Goal failed with exception: {e}")
            
            result = ExecutionResult(
                plan_id="",
                goal=goal,
                success=False,
                step_results=[],
                total_tokens=0,
                total_cost=0.0,
                duration_seconds=datetime.now().timestamp() - start_time,
                error=str(e)
            )
            
            self._execution_history.append(result)
            return result
            
        finally:
            self._active_executions.pop(execution_id, None)
    
    async def achieve_stream(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        strategy: Optional[PlanningStrategy] = None
    ) -> AsyncGenerator[StepResult, None]:
        """
        Achieve a goal with streaming step results.
        
        Yields:
            StepResult for each completed step
        """
        execution_id = str(uuid.uuid4())[:8]
        
        # Build planning context
        plan_context = self._build_planning_context(goal, context or {})
        
        # Create plan
        plan = self.planner.create_plan(goal, plan_context, strategy)
        
        if not plan.is_valid:
            raise RuntimeError(f"Plan validation failed: {plan.validation_errors}")
        
        # Execute with streaming
        exec_context = ExecutionContext(plan_id=plan.id, goal=goal)
        self._active_executions[execution_id] = exec_context
        
        try:
            async for step_result in self.executor.execute_stream(plan, exec_context):
                yield step_result
                
                # Update metrics
                exec_context.total_tokens += step_result.tokens_used
                exec_context.total_cost += step_result.cost
            
            # Finalize
            step_results = list(exec_context.step_results.values())
            success = all(r.success for r in step_results)
            
            result = ExecutionResult(
                plan_id=plan.id,
                goal=goal,
                success=success,
                step_results=step_results,
                total_tokens=exec_context.total_tokens,
                total_cost=exec_context.total_cost,
                duration_seconds=0,  # Will be set by caller
                metadata={"execution_id": execution_id}
            )
            
            self._execution_history.append(result)
            self._update_metrics(result)
            
        finally:
            self._active_executions.pop(execution_id, None)
    
    def _build_planning_context(self, goal: str, context: Dict[str, Any]) -> PlanningContext:
        """Build planning context from input."""
        return PlanningContext(
            goal=goal,
            files=context.get("files", []),
            history=context.get("history", []),
            constraints=context.get("constraints", {}),
            available_tools=[t.name for t in self.registry.list_tools()],
            budget_tokens=context.get("budget_tokens", self.config.budgets.max_tokens_per_day),
            budget_cost=context.get("budget_cost", self.config.budgets.max_cost_per_day),
            max_steps=context.get("max_steps", self.config.max_plan_steps),
            preferences=context.get("preferences", {})
        )
    
    def _check_budget_for_goal(self, goal: str) -> bool:
        """Check if budget allows for goal execution."""
        # Rough estimate based on goal complexity
        estimated_tokens = len(goal) * 100  # Very rough
        estimated_cost = estimated_tokens / 1000 * 0.01
        
        allowed, _ = self.budget.check_budget(BudgetType.TOKENS_DAY, estimated_tokens)
        if not allowed:
            return False
        
        allowed, _ = self.budget.check_budget(BudgetType.COST_DAY, estimated_cost)
        return allowed
    
    def _update_metrics(self, result: ExecutionResult) -> None:
        """Update system metrics."""
        self._metrics.total_goals += 1
        if result.success:
            self._metrics.successful_goals += 1
        else:
            self._metrics.failed_goals += 1
        
        self._metrics.total_steps_executed += len(result.step_results)
        self._metrics.total_tokens_used += result.total_tokens
        self._metrics.total_cost += result.total_cost
        
        # Update average
        total = self._metrics.total_goals
        self._metrics.avg_execution_time = (
            (self._metrics.avg_execution_time * (total - 1) + result.duration_seconds) / total
        )
        
        # Track tool usage
        for step_result in result.step_results:
            self._metrics.tools_used[step_result.tool] = \
                self._metrics.tools_used.get(step_result.tool, 0) + 1
    
    # ==================== Query Methods ====================
    
    def get_status(self) -> SystemStatus:
        """Get overall system status."""
        # Component statuses
        components = {
            "registry": "ready" if self.registry._initialized else "initializing",
            "budget": "running" if self.budget._running else "stopped",
            "memory": "ready",
            "observability": "running" if self.observability._running else "stopped",
            "planner": "ready",
            "executor": "running" if self.executor._running else "idle",
            "mcp": "running" if self.mcp._running else "stopped"
        }
        
        # Resource usage
        budget_status = self.budget.get_status()
        memory_stats = self.memory.get_stats()
        
        return SystemStatus(
            automation_id=self.automation_id,
            status="ready",
            components=components,
            active_executions=len(self._active_executions),
            total_executions=len(self._execution_history),
            uptime_seconds=datetime.now().timestamp() - self.start_time,
            resource_usage={
                "budget": budget_status,
                "memory": memory_stats
            }
        )
    
    def get_history(self, limit: int = 50) -> List[ExecutionResult]:
        """Get execution history."""
        return self._execution_history[-limit:]
    
    def get_metrics(self) -> AutomationMetrics:
        """Get system metrics."""
        return self._metrics
    
    def get_execution(self, execution_id: str) -> Optional[ExecutionResult]:
        """Get a specific execution result."""
        for result in self._execution_history:
            if result.metadata.get("execution_id") == execution_id:
                return result
        return None
    
    # ==================== Callbacks ====================
    
    def on_goal_complete(self, callback: Callable[[str, ExecutionResult], None]) -> None:
        """Register callback for goal completion."""
        self._goal_callbacks.append(callback)
    
    def on_step_complete(self, callback: Callable[[StepResult], None]) -> None:
        """Register callback for step completion."""
        self._step_callbacks.append(callback)
        self.executor.add_progress_callback(callback)
    
    # ==================== Planning Only ====================
    
    def plan(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        strategy: Optional[PlanningStrategy] = None
    ) -> ExecutionPlan:
        """Create a plan without executing."""
        plan_context = self._build_planning_context(goal, context or {})
        return self.planner.create_plan(goal, plan_context, strategy)
    
    # ==================== Memory Access ====================
    
    def recall(self, similar_goal: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Recall similar past executions."""
        return self.memory.recall(similar_goal, limit)
    
    def get_patterns(self, task_type: str) -> List[Any]:
        """Get learned patterns for a task type."""
        return self.memory.get_patterns(task_type)
    
    def get_skill_effectiveness(self, tool: str) -> Optional[Dict[str, Any]]:
        """Get effectiveness metrics for a tool."""
        return self.memory.get_skill_effectiveness(tool)
    
    # ==================== Budget Management ====================
    
    def check_budget(self, budget_type: BudgetType, amount: float) -> bool:
        """Check if budget allows an amount."""
        allowed, _ = self.budget.check_budget(budget_type, amount)
        return allowed
    
    def get_budget_status(self) -> Dict[str, Any]:
        """Get current budget status."""
        return self.budget.get_status()
    
    # ==================== MCP Management ====================
    
    async def start_mcp_server(self, name: str) -> bool:
        """Start an MCP server."""
        return await self.mcp.start_server(name)
    
    async def stop_mcp_server(self, name: str) -> bool:
        """Stop an MCP server."""
        return await self.mcp.stop_server(name)
    
    def list_mcp_servers(self) -> List[Dict[str, Any]]:
        """List all MCP servers."""
        return self.mcp.list_servers()
    
    # ==================== Context Manager ====================
    
    async def __aenter__(self) -> "KiloSwarmAutomation":
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.shutdown()


# Global automation instance
_default_automation: Optional[KiloSwarmAutomation] = None


def get_automation(config: Optional[AutomationConfig] = None) -> KiloSwarmAutomation:
    """Get or create default automation instance."""
    global _default_automation
    if _default_automation is None:
        _default_automation = KiloSwarmAutomation(config)
    return _default_automation


def reset_automation() -> None:
    """Reset default automation (for testing)."""
    global _default_automation
    if _default_automation:
        asyncio.run(_default_automation.shutdown())
    _default_automation = None


# Convenience functions for simple usage
async def achieve(
    goal: str,
    context: Optional[Dict[str, Any]] = None,
    config: Optional[AutomationConfig] = None
) -> ExecutionResult:
    """Simple one-shot goal achievement."""
    automation = get_automation(config)
    await automation.initialize()
    try:
        return await automation.achieve(goal, context)
    finally:
        await automation.shutdown()


def achieve_sync(
    goal: str,
    context: Optional[Dict[str, Any]] = None,
    config: Optional[AutomationConfig] = None
) -> ExecutionResult:
    """Synchronous one-shot goal achievement."""
    return asyncio.run(achieve(goal, context, config))


# CLI entry point
def main():
    """CLI for KiloSwarm Automation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="KiloSwarm Automation")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # achieve command
    achieve_parser = subparsers.add_parser('achieve', help='Achieve a goal')
    achieve_parser.add_argument('goal', help='Goal description')
    achieve_parser.add_argument('--files', nargs='*', help='Context files')
    achieve_parser.add_argument('--strategy', choices=[s.value for s in PlanningStrategy], default='least_to_most')
    achieve_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # plan command
    plan_parser = subparsers.add_parser('plan', help='Create a plan')
    plan_parser.add_argument('goal', help='Goal description')
    plan_parser.add_argument('--files', nargs='*', help='Context files')
    plan_parser.add_argument('--strategy', choices=[s.value for s in PlanningStrategy], default='least_to_most')
    plan_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # status command
    status_parser = subparsers.add_parser('status', help='Show system status')
    status_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # history command
    history_parser = subparsers.add_parser('history', help='Show execution history')
    history_parser.add_argument('--limit', type=int, default=20, help='Max results')
    history_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # recall command
    recall_parser = subparsers.add_parser('recall', help='Recall similar executions')
    recall_parser.add_argument('goal', help='Goal to search for')
    recall_parser.add_argument('--limit', type=int, default=10, help='Max results')
    recall_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # metrics command
    metrics_parser = subparsers.add_parser('metrics', help='Show metrics')
    metrics_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # mcp command
    mcp_parser = subparsers.add_parser('mcp', help='Manage MCP servers')
    mcp_subparsers = mcp_parser.add_subparsers(dest='mcp_command')
    mcp_subparsers.add_parser('list', help='List servers')
    start_parser = mcp_subparsers.add_parser('start', help='Start server')
    start_parser.add_argument('name', help='Server name')
    stop_parser = mcp_subparsers.add_parser('stop', help='Stop server')
    stop_parser.add_argument('name', help='Server name')
    
    args = parser.parse_args()
    
    automation = get_automation()
    
    if args.command == 'achieve':
        context = {"files": args.files or []}
        strategy = PlanningStrategy(args.strategy)
        
        async def run():
            await automation.initialize()
            try:
                result = await automation.achieve(args.goal, context, strategy)
                return result
            finally:
                await automation.shutdown()
        
        result = asyncio.run(run())
        
        if args.json:
            import json
            print(json.dumps(result.__dict__, indent=2, default=str))
        else:
            print(f"Goal: {result.goal}")
            print(f"Success: {result.success}")
            print(f"Steps: {len(result.step_results)}")
            print(f"Tokens: {result.total_tokens}")
            print(f"Cost: ${result.total_cost:.4f}")
            print(f"Duration: {result.duration_seconds:.1f}s")
            if result.error:
                print(f"Error: {result.error}")
    
    elif args.command == 'plan':
        context = {"files": args.files or []}
        strategy = PlanningStrategy(args.strategy)
        
        plan = automation.plan(args.goal, context, strategy)
        
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
        else:
            print(f"Plan: {plan.id}")
            print(f"Goal: {plan.goal}")
            print(f"Steps: {len(plan.steps)}")
            print(f"Estimated tokens: {plan.estimated_total_tokens}")
            print(f"Estimated cost: ${plan.estimated_total_cost:.4f}")
            print(f"Risk level: {plan.risk_level.value}")
            for step in plan.steps:
                deps = f" (depends: {', '.join(step.depends_on)})" if step.depends_on else ""
                print(f"  {step.id}: {step.tool}{deps} - {step.description}")
    
    elif args.command == 'status':
        status = automation.get_status()
        
        if args.json:
            print(json.dumps(status.__dict__, indent=2, default=str))
        else:
            print(f"Automation: {status.automation_id}")
            print(f"Status: {status.status}")
            print(f"Uptime: {status.uptime_seconds:.0f}s")
            print(f"Active executions: {status.active_executions}")
            print(f"Total executions: {status.total_executions}")
            print("Components:")
            for comp, state in status.components.items():
                print(f"  {comp}: {state}")
    
    elif args.command == 'history':
        history = automation.get_history(args.limit)
        
        if args.json:
            print(json.dumps([r.__dict__ for r in history], indent=2, default=str))
        else:
            for r in history:
                status = "[OK]" if r.success else "[FAIL]"
                print(f"{status} {r.goal[:80]} ({r.duration_seconds:.1f}s, {r.total_tokens} tokens)")
    
    elif args.command == 'recall':
        results = automation.recall(args.goal, args.limit)
        
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for r in results:
                status = "✓" if r["success"] else "✗"
                print(f"{status} {r['goal'][:80]} (similarity: {r.get('similarity_score', 0):.2f})")
    
    elif args.command == 'metrics':
        metrics = automation.get_metrics()
        
        if args.json:
            print(json.dumps(metrics.__dict__, indent=2))
        else:
            print(f"Total goals: {metrics.total_goals}")
            print(f"Successful: {metrics.successful_goals}")
            print(f"Failed: {metrics.failed_goals}")
            print(f"Success rate: {metrics.successful_goals/max(1,metrics.total_goals):.1%}")
            print(f"Total steps: {metrics.total_steps_executed}")
            print(f"Total tokens: {metrics.total_tokens_used}")
            print(f"Total cost: ${metrics.total_cost:.4f}")
            print(f"Avg execution time: {metrics.avg_execution_time:.1f}s")
            print("Tools used:")
            for tool, count in sorted(metrics.tools_used.items(), key=lambda x: -x[1]):
                print(f"  {tool}: {count}")
    
    elif args.command == 'mcp':
        if args.mcp_command == 'list':
            servers = automation.list_mcp_servers()
            for s in servers:
                print(f"{s['name']} ({s['transport']}) - {s['status']}")
        
        elif args.mcp_command == 'start':
            async def run():
                await automation.initialize()
                result = await automation.start_mcp_server(args.name)
                print(f"Started {args.name}: {result}")
            asyncio.run(run())
        
        elif args.mcp_command == 'stop':
            async def run():
                await automation.initialize()
                result = await automation.stop_mcp_server(args.name)
                print(f"Stopped {args.name}: {result}")
            asyncio.run(run())


if __name__ == "__main__":
    main()
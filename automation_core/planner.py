"""
Auto Planner - Generates execution plans from natural language goals.

Uses reasoning engines (LeastToMost, HTN, ReAct) and tool registry
to create validated, cost-estimated execution plans.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from enum import Enum
from collections import defaultdict

from .registry import ToolCapability

logger = logging.getLogger(__name__)


class PlanningStrategy(Enum):
    """Planning strategy to use."""
    LEAST_TO_MOST = "least_to_most"     # Break down into subtasks
    HTN = "htn"                          # Hierarchical Task Network
    REACT = "react"                      # Reasoning + Acting
    BACKWARD = "backward"                # Backward chaining from goal
    FORWARD = "forward"                  # Forward chaining from state


class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class PlanStep:
    """A single step in an execution plan."""
    id: str
    tool: str
    args: Dict[str, Any]
    depends_on: List[str] = field(default_factory=list)
    estimated_tokens: int = 100
    estimated_cost: float = 0.0
    estimated_latency_ms: int = 1000
    fallback_tool: Optional[str] = None
    risk_level: RiskLevel = RiskLevel.LOW
    description: str = ""
    # Runtime
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    actual_tokens: int = 0
    actual_cost: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["risk_level"] = self.risk_level.value
        data["status"] = self.status.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanStep":
        data = data.copy()
        data["risk_level"] = RiskLevel(data.get("risk_level", "low"))
        data["status"] = StepStatus(data.get("status", "pending"))
        return cls(**data)


@dataclass
class ExecutionPlan:
    """Complete execution plan for a goal."""
    id: str
    goal: str
    steps: List[PlanStep]
    dependencies: Dict[str, List[str]] = field(default_factory=dict)  # step_id -> [dep_ids]
    estimated_total_tokens: int = 0
    estimated_total_cost: float = 0.0
    estimated_total_latency_ms: int = 0
    risk_level: RiskLevel = RiskLevel.LOW
    requires_approval: List[str] = field(default_factory=list)  # step_ids
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    # Validation
    validation_errors: List[str] = field(default_factory=list)
    is_valid: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["risk_level"] = self.risk_level.value
        data["steps"] = [s.to_dict() for s in self.steps]
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionPlan":
        data = data.copy()
        data["risk_level"] = RiskLevel(data.get("risk_level", "low"))
        data["steps"] = [PlanStep.from_dict(s) for s in data.get("steps", [])]
        return cls(**data)
    
    def get_step(self, step_id: str) -> Optional[PlanStep]:
        """Get step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None
    
    def get_ready_steps(self, completed: Set[str]) -> List[PlanStep]:
        """Get steps that are ready to execute (dependencies met)."""
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(dep in completed for dep in step.depends_on):
                ready.append(step)
        return ready
    
    def get_parallel_groups(self) -> List[List[PlanStep]]:
        """Group steps that can run in parallel."""
        groups = []
        remaining = {s.id: s for s in self.steps}
        completed = set()
        
        while remaining:
            ready = []
            for step_id, step in remaining.items():
                if all(dep in completed for dep in step.depends_on):
                    ready.append(step)
            
            if not ready:
                # Circular dependency or error
                break
            
            groups.append(ready)
            for step in ready:
                completed.add(step.id)
                del remaining[step.id]
        
        return groups


@dataclass
class PlanningContext:
    """Context for planning."""
    goal: str
    files: List[str] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    available_tools: List[str] = field(default_factory=list)
    budget_tokens: int = 100000
    budget_cost: float = 10.0
    max_steps: int = 50
    preferences: Dict[str, Any] = field(default_factory=dict)


class PlanValidator:
    """Validates execution plans."""
    
    def __init__(self, tool_registry):
        self.tool_registry = tool_registry
    
    def validate(self, plan: ExecutionPlan) -> Tuple[bool, List[str]]:
        """Validate a plan and return (is_valid, errors)."""
        errors = []
        
        # Check step count
        if len(plan.steps) > 50:
            errors.append(f"Too many steps: {len(plan.steps)} (max 50)")
        
        # Validate each step
        step_ids = {s.id for s in plan.steps}
        
        for step in plan.steps:
            # Check tool exists
            tool = self.tool_registry.get_tool(step.tool)
            if not tool:
                errors.append(f"Step {step.id}: Tool not found: {step.tool}")
                continue
            
            # Check args against schema
            if not self._validate_args(tool, step.args):
                errors.append(f"Step {step.id}: Invalid args for {step.tool}")
            
            # Check dependencies exist
            for dep in step.depends_on:
                if dep not in step_ids:
                    errors.append(f"Step {step.id}: Dependency not found: {dep}")
            
            # Check fallback tool
            if step.fallback_tool:
                fallback = self.tool_registry.get_tool(step.fallback_tool)
                if not fallback:
                    errors.append(f"Step {step.id}: Fallback tool not found: {step.fallback_tool}")
        
        # Check for cycles
        if self._has_cycles(plan):
            errors.append("Plan has circular dependencies")
        
        # Check budget
        if plan.estimated_total_tokens > 1000000:
            errors.append(f"Estimated tokens exceed limit: {plan.estimated_total_tokens}")
        
        if plan.estimated_total_cost > 100.0:
            errors.append(f"Estimated cost exceeds limit: ${plan.estimated_total_cost:.2f}")
        
        plan.validation_errors = errors
        plan.is_valid = len(errors) == 0
        
        return plan.is_valid, errors
    
    def _validate_args(self, tool: Any, args: Dict[str, Any]) -> bool:
        """Validate args against tool schema."""
        try:
            # Basic validation - check required fields
            schema = tool.schema if hasattr(tool, 'schema') else {}
            required = schema.get("required", [])
            properties = schema.get("properties", {})
            
            for req in required:
                if req not in args:
                    return False
            
            # Type checking (simplified)
            for key, value in args.items():
                if key in properties:
                    expected_type = properties[key].get("type")
                    if expected_type and not self._check_type(value, expected_type):
                        return False
            
            return True
        except Exception:
            return False
    
    def _check_type(self, value: Any, expected_type: str) -> bool:
        """Check if value matches expected JSON schema type."""
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "object": dict,
            "array": list
        }
        expected = type_map.get(expected_type)
        if expected:
            return isinstance(value, expected)
        return True
    
    def _has_cycles(self, plan: ExecutionPlan) -> bool:
        """Check for circular dependencies using DFS."""
        graph = {s.id: set(s.depends_on) for s in plan.steps}
        visited = set()
        rec_stack = set()
        
        def dfs(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            for neighbor in graph.get(node, []):
                if neighbor not in visited:
                    if dfs(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True
            
            rec_stack.remove(node)
            return False
        
        for node in graph:
            if node not in visited:
                if dfs(node):
                    return True
        return False


class AutoPlanner:
    """
    Auto-planner that generates execution plans from natural language goals.
    
    Uses reasoning engines and tool registry to create validated plans
    with cost estimates, risk assessment, and approval requirements.
    """
    
    def __init__(
        self,
        tool_registry,
        reasoning_engine=None,
        memory=None,
        config=None
    ):
        self.tool_registry = tool_registry
        self.reasoning_engine = reasoning_engine
        self.memory = memory
        self.config = config
        
        # Validator
        self.validator = PlanValidator(tool_registry)
        
        # Planning strategies
        self.strategies = {
            PlanningStrategy.LEAST_TO_MOST: self._plan_least_to_most,
            PlanningStrategy.HTN: self._plan_htn,
            PlanningStrategy.REACT: self._plan_react,
            PlanningStrategy.BACKWARD: self._plan_backward,
            PlanningStrategy.FORWARD: self._plan_forward
        }
        
        # Default strategy
        self.default_strategy = PlanningStrategy.LEAST_TO_MOST
        
        # Cache for similar plans
        self._plan_cache: Dict[str, ExecutionPlan] = {}
    
    def create_plan(
        self,
        goal: str,
        context: Optional[PlanningContext] = None,
        strategy: Optional[PlanningStrategy] = None
    ) -> ExecutionPlan:
        """
        Create an execution plan for a goal.
        
        Args:
            goal: Natural language goal
            context: Planning context (files, history, constraints)
            strategy: Planning strategy to use
        
        Returns:
            Validated ExecutionPlan
        """
        strategy = strategy or self.default_strategy
        
        # Build context if not provided
        if context is None:
            context = PlanningContext(goal=goal)
            # Get available tools
            context.available_tools = [t.name for t in self.tool_registry.list_tools()]
        else:
            print(f'DEBUG: planner.create_plan context.available_tools={len(context.available_tools)}')
            tools = self.tool_registry.list_tools()
            print(f'DEBUG: planner tool_registry tools={len(tools)}')
        
        # Check memory for similar plans
        if self.memory:
            similar = self.memory.recall(goal, limit=3)
            if similar:
                context.history = similar
        
        # Generate plan using selected strategy
        plan_func = self.strategies.get(strategy, self._plan_least_to_most)
        plan = plan_func(goal, context)
        
        # Validate plan
        is_valid, errors = self.validator.validate(plan)
        
        if not is_valid:
            logger.warning(f"Plan validation failed: {errors}")
            # Try to fix common issues
            plan = self._fix_plan(plan, errors, context)
            is_valid, errors = self.validator.validate(plan)
        
        plan.metadata["strategy"] = strategy.value
        plan.metadata["context"] = {
            "files": context.files,
            "constraints": context.constraints,
            "budget_tokens": context.budget_tokens,
            "budget_cost": context.budget_cost
        }
        
        logger.info(f"Created plan {plan.id} for goal: {goal[:80]} ({len(plan.steps)} steps)")
        
        return plan
    
    def _plan_least_to_most(self, goal: str, context: PlanningContext) -> ExecutionPlan:
        """Plan using least-to-most decomposition."""
        steps = []
        step_counter = 0
        
        # Analyze goal to determine task type
        task_type = self._classify_task(goal)
        
        # Get relevant tools
        tools = self._select_tools(goal, context)
        
        # Decompose based on task type
        if task_type == "fileops":
            steps = self._decompose_fileops(goal, tools, context)
        elif task_type == "coding":
            steps = self._decompose_coding(goal, tools, context)
        elif task_type == "analysis":
            steps = self._decompose_analysis(goal, tools, context)
        elif task_type == "deployment":
            steps = self._decompose_deployment(goal, tools, context)
        elif task_type == "research":
            steps = self._decompose_research(goal, tools, context)
        else:
            steps = self._decompose_generic(goal, tools, context)
        
        # Assign IDs and dependencies
        for i, step in enumerate(steps):
            step.id = f"step_{i+1}"
            step_counter += 1
        
        # Add sequential dependencies by default
        for i in range(1, len(steps)):
            steps[i].depends_on = [steps[i-1].id]
        
        return self._finalize_plan(goal, steps)
    
    def _plan_htn(self, goal: str, context: PlanningContext) -> ExecutionPlan:
        """Plan using Hierarchical Task Network."""
        # This would integrate with the HTN planner from autonomous module
        # For now, fall back to least-to-most
        return self._plan_least_to_most(goal, context)
    
    def _plan_react(self, goal: str, context: PlanningContext) -> ExecutionPlan:
        """Plan using ReAct (Reasoning + Acting) pattern."""
        steps = []
        
        # Initial reasoning step
        steps.append(PlanStep(
            id="step_1",
            tool="reasoning_react",
            args={"problem": goal, "context": context.history},
            description="Analyze goal and plan approach",
            estimated_tokens=5000,
            estimated_cost=0.01,
            estimated_latency_ms=10000
        ))
        
        # Then use reasoning engine to generate steps
        if self.reasoning_engine:
            # Would call reasoning engine here
            pass
        
        # For now, fall back
        return self._plan_least_to_most(goal, context)
    
    def _plan_backward(self, goal: str, context: PlanningContext) -> ExecutionPlan:
        """Plan using backward chaining from goal."""
        # Start from goal and work backwards
        # For now, fall back
        return self._plan_least_to_most(goal, context)
    
    def _plan_forward(self, goal: str, context: PlanningContext) -> ExecutionPlan:
        """Plan using forward chaining from current state."""
        # Start from current state and work forward
        # For now, fall back
        return self._plan_least_to_most(goal, context)
    
    def _classify_task(self, goal: str) -> str:
        """Classify the task type from goal."""
        goal_lower = goal.lower()
        
        # Check for analysis/security first (more specific)
        if any(kw in goal_lower for kw in ["analyze", "review", "audit", "inspect", "check", "security", "vulnerability"]):
            return "analysis"
        # Check for deployment
        elif any(kw in goal_lower for kw in ["deploy", "release", "publish", "ci/cd", "pipeline", "kubernetes", "docker"]):
            return "deployment"
        # Check for research
        elif any(kw in goal_lower for kw in ["research", "search", "find", "learn", "explore", "investigate"]):
            return "research"
        # Check for simple file operations (check BEFORE coding)
        elif any(kw in goal_lower for kw in ["read file", "read the file", "write file", "write to file", "create file", "delete file", "list files", "list directory", "read the", "write the", "create the", "create a file", "write a file", "read a file"]):
            return "fileops"
        # Check for coding (more general, check last)
        elif any(kw in goal_lower for kw in ["implement", "function", "class", "api", "bug", "fix", "refactor", "write code", "code ", "create ", "make ", "write ", "generate ", "build ", "script"]):
            return "coding"
        return "general"
    
    def _select_tools(self, goal: str, context: PlanningContext) -> List[Any]:
        """Select relevant tools for the goal."""
        # Search tool registry by query
        tools = self.tool_registry.find_tools(query=goal, limit=20)
        
        # Also get tools by capability based on task type
        task_type = self._classify_task(goal)
        capability_map = {
            "fileops": [ToolCapability.READ, ToolCapability.WRITE],
            "coding": [ToolCapability.READ, ToolCapability.WRITE, ToolCapability.EXECUTE, ToolCapability.SEARCH, ToolCapability.REASON],
            "analysis": [ToolCapability.READ, ToolCapability.SEARCH, ToolCapability.ANALYZE, ToolCapability.EXECUTE, ToolCapability.REASON],
            "deployment": [ToolCapability.DEPLOY, ToolCapability.EXECUTE, ToolCapability.READ],
            "research": [ToolCapability.SEARCH, ToolCapability.QUERY, ToolCapability.READ, ToolCapability.REASON],
            "general": [ToolCapability.READ, ToolCapability.WRITE, ToolCapability.EXECUTE, ToolCapability.SEARCH, ToolCapability.REASON],
        }
        
        # Add capability-based tools
        for cap in capability_map.get(task_type, []):
            cap_tools = self.tool_registry.get_tools_by_capability(cap)
            for tool in cap_tools:
                if tool not in tools:
                    tools.append(tool)
        
        # Filter by preferences
        if context.preferences.get("local_only"):
            tools = [t for t in tools if t.source.value == "local"]
        elif context.preferences.get("mcp_only"):
            tools = [t for t in tools if t.source.value == "mcp"]
        
        # Deduplicate
        seen = set()
        unique_tools = []
        for tool in tools:
            if tool.name not in seen:
                seen.add(tool.name)
                unique_tools.append(tool)
        
        return unique_tools
    
    def _find_tool(self, tools: List, capability: ToolCapability = None, name_pattern: str = None) -> Optional[str]:
        """Find a tool name by capability or name pattern, preferring more specific tools."""
        # Define tool preferences for different purposes
        # Lower index = higher preference
        preferences = {
            ToolCapability.REASON: ["reasoning", "react", "think"],
            ToolCapability.SEARCH: ["websearch", "search"],
            ToolCapability.READ: ["read_file", "read"],
            ToolCapability.WRITE: ["write_file", "write"],
            ToolCapability.EXECUTE: ["shell", "bash", "exec"],
            ToolCapability.QUERY: ["query", "db_query"],
            ToolCapability.DATABASE: ["db_query", "db_schema"],
        }
        
        # Helper: check if tool matches preference (handles local_ and local_arm_ prefixes)
        def matches_pref(tool_name, pref):
            # Check both exact and with prefixes
            return pref in tool_name or f"local_{pref}" in tool_name or f"local_arm_{pref}" in tool_name
        
        def is_gdrive(tool_name):
            return "gdrive" in tool_name.lower()
        
        # First, try exact capability match with preference for specific tools
        if capability:
            prefs = preferences.get(capability, [])
            # First pass: prefer tools matching preference patterns (non-gdrive)
            for pref in prefs:
                for tool in tools:
                    if capability in tool.capabilities and matches_pref(tool.name, pref) and not is_gdrive(tool.name):
                        return tool.name
            # Second pass: any tool with capability (non-gdrive)
            for tool in tools:
                if capability in tool.capabilities and not is_gdrive(tool.name):
                    return tool.name
            # Third pass: any tool with capability
            for tool in tools:
                if capability in tool.capabilities:
                    return tool.name
        
        # Then try name pattern
        if name_pattern:
            # First pass: prefer non-gdrive tools with pattern
            for tool in tools:
                if matches_pref(tool.name, name_pattern) and not is_gdrive(tool.name):
                    return tool.name
            # Second pass: any tool with pattern
            for tool in tools:
                if matches_pref(tool.name, name_pattern):
                    return tool.name
        
        # Special handling for reasoning - prefer search tools as fallback
        if name_pattern == "reasoning":
            search_tool = self._find_tool(tools, ToolCapability.SEARCH)
            if search_tool:
                return search_tool
        
        # Fallback: first non-gdrive tool
        for tool in tools:
            if not is_gdrive(tool.name):
                return tool.name
        
        return tools[0].name if tools else None
    
    def _decompose_coding(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Decompose coding task."""
        steps = []
        
        # 1. Analyze requirements
        reasoning_tool = self._find_tool(tools, name_pattern="reasoning") or self._find_tool(tools, ToolCapability.REASON)
        steps.append(self._make_step(
            "analyze_requirements",
            reasoning_tool,
            {"problem": f"Analyze requirements for: {goal}", "context": context.history},
            "Analyze and understand the coding requirements"
        ))
        
        # 2. Search for relevant patterns/code
        search_tool = self._find_tool(tools, ToolCapability.SEARCH) or self._find_tool(tools, name_pattern="websearch")
        steps.append(self._make_step(
            "search_patterns",
            search_tool,
            {"query": f"best practices {goal}", "max_results": 5},
            "Search for relevant patterns and best practices"
        ))
        
        # 3. Read existing files
        read_tool = self._find_tool(tools, ToolCapability.READ) or self._find_tool(tools, name_pattern="read_file")
        for file in context.files[:5]:
            steps.append(self._make_step(
                f"read_{file.replace('/', '_').replace('.', '_')}",
                read_tool,
                {"path": file},
                f"Read existing file: {file}"
            ))
        
        # 4. Implement
        write_tool = self._find_tool(tools, ToolCapability.WRITE) or self._find_tool(tools, name_pattern="write_file")
        steps.append(self._make_step(
            "implement",
            write_tool,
            {"path": context.files[0] if context.files else "output.py", "content": "# Implementation here"},
            "Implement the solution"
        ))
        
        # 5. Test
        shell_tool = self._find_tool(tools, ToolCapability.EXECUTE) or self._find_tool(tools, name_pattern="shell")
        steps.append(self._make_step(
            "test",
            shell_tool,
            {"command": "python -m pytest -xvs"},
            "Run tests"
        ))
        
        return steps
    
    def _decompose_analysis(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Decompose analysis task."""
        steps = []
        
        # 1. Define analysis scope
        reasoning_tool = self._find_tool(tools, name_pattern="reasoning") or self._find_tool(tools, ToolCapability.REASON)
        steps.append(self._make_step(
            "define_scope",
            reasoning_tool,
            {"problem": f"Define analysis scope for: {goal}", "context": context.history},
            "Define the scope and objectives of analysis"
        ))
        
        # 2. Gather data
        read_tool = self._find_tool(tools, ToolCapability.READ) or self._find_tool(tools, name_pattern="read_file")
        for file in context.files[:10]:
            steps.append(self._make_step(
                f"read_{file.replace('/', '_').replace('.', '_')}",
                read_tool,
                {"path": file},
                f"Read file for analysis: {file}"
            ))
        
        # 3. Run analysis tools
        shell_tool = self._find_tool(tools, ToolCapability.EXECUTE) or self._find_tool(tools, name_pattern="shell")
        steps.append(self._make_step(
            "run_analysis",
            shell_tool,
            {"command": f"echo 'Running analysis for: {goal}'"},
            "Execute analysis"
        ))
        
        # 4. Generate report
        write_tool = self._find_tool(tools, ToolCapability.WRITE) or self._find_tool(tools, name_pattern="write_file")
        steps.append(self._make_step(
            "generate_report",
            write_tool,
            {"path": "analysis_report.md", "content": "# Analysis Report\n\nResults here"},
            "Generate analysis report"
        ))
        
        return steps
    
    def _decompose_deployment(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Decompose deployment task."""
        steps = []
        
        read_tool = self._find_tool(tools, ToolCapability.READ) or self._find_tool(tools, name_pattern="read_file")
        shell_tool = self._find_tool(tools, ToolCapability.EXECUTE) or self._find_tool(tools, name_pattern="shell")
        
        # 1. Check configuration
        steps.append(self._make_step(
            "check_config",
            read_tool,
            {"path": "docker-compose.yml" if Path("docker-compose.yml").exists() else "Dockerfile"},
            "Check deployment configuration"
        ))
        
        # 2. Build
        steps.append(self._make_step(
            "build",
            shell_tool,
            {"command": "docker compose build" if Path("docker-compose.yml").exists() else "docker build -t app ."},
            "Build deployment artifacts"
        ))
        
        # 3. Test build
        steps.append(self._make_step(
            "test_build",
            shell_tool,
            {"command": "docker compose run --rm app pytest" if Path("docker-compose.yml").exists() else "echo 'Test build'"},
            "Test the build"
        ))
        
        # 4. Deploy
        steps.append(self._make_step(
            "deploy",
            shell_tool,
            {"command": "docker compose up -d" if Path("docker-compose.yml").exists() else "echo 'Deploy'"},
            "Deploy to target environment"
        ))
        
        return steps
    
    def _decompose_research(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Decompose research task."""
        steps = []
        
        search_tool = self._find_tool(tools, ToolCapability.SEARCH) or self._find_tool(tools, name_pattern="websearch")
        rag_tool = self._find_tool(tools, ToolCapability.QUERY) or self._find_tool(tools, name_pattern="rag_query")
        reasoning_tool = self._find_tool(tools, name_pattern="reasoning") or self._find_tool(tools, ToolCapability.REASON)
        write_tool = self._find_tool(tools, ToolCapability.WRITE) or self._find_tool(tools, name_pattern="write_file")
        
        # 1. Search web
        steps.append(self._make_step(
            "web_search",
            search_tool,
            {"query": goal, "max_results": 10},
            "Search for information on the topic"
        ))
        
        # 2. Query RAG if available
        if rag_tool:
            steps.append(self._make_step(
                "rag_query",
                rag_tool,
                {"query": goal, "top_k": 5},
                "Query internal knowledge base"
            ))
        
        # 3. Synthesize findings
        steps.append(self._make_step(
            "synthesize",
            reasoning_tool,
            {"problem": f"Synthesize research findings for: {goal}", "context": context.history},
            "Synthesize and summarize findings"
        ))
        
        # 4. Create report
        steps.append(self._make_step(
            "create_report",
            write_tool,
            {"path": "research_report.md", "content": "# Research Report\n\nFindings here"},
            "Create research report"
        ))
        
        return steps
    
    def _decompose_fileops(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Decompose simple file operations."""
        steps = []
        goal_lower = goal.lower()
        
        # Extract file path from goal
        import re
        path_match = re.search(r'[\'"]([^\'"]+)[\'"]|(\S+\.\w+)', goal)
        file_path = path_match.group(1) or path_match.group(2) if path_match else None
        
        if "read" in goal_lower:
            read_tool = self._find_tool(tools, ToolCapability.READ) or self._find_tool(tools, name_pattern="read_file")
            if read_tool and file_path:
                steps.append(self._make_step(
                    "read_file",
                    read_tool,
                    {"path": file_path},
                    f"Read file: {file_path}"
                ))
        
        elif "write" in goal_lower or "create" in goal_lower:
            write_tool = self._find_tool(tools, ToolCapability.WRITE) or self._find_tool(tools, name_pattern="write_file")
            # Extract content if present
            content_match = re.search(r'(?:with content|content:|containing)[\s:]+[\'"]([^\'"]+)[\'"]', goal, re.IGNORECASE)
            content = content_match.group(1) if content_match else "# Content here"
            if write_tool and file_path:
                steps.append(self._make_step(
                    "write_file",
                    write_tool,
                    {"path": file_path, "content": content},
                    f"Write file: {file_path}"
                ))
        
        elif "delete" in goal_lower:
            # Would need delete tool
            pass
        
        elif "list" in goal_lower:
            # Would need list tool
            pass
        
        return steps
    
    def _decompose_generic(self, goal: str, tools: List, context: PlanningContext) -> List[PlanStep]:
        """Generic decomposition fallback."""
        steps = []
        
        # Use first available tool
        primary_tool = tools[0].name if tools else None
        
        steps.append(self._make_step(
            "execute",
            primary_tool,
            {"query" if primary_tool and "search" in primary_tool else "command": goal},
            f"Execute: {goal}"
        ))
        
        return steps
    
    def _make_step(
        self,
        base_id: str,
        tool: Optional[str],
        args: Dict[str, Any],
        description: str,
        estimated_tokens: int = 1000,
        estimated_cost: float = 0.001,
        estimated_latency_ms: int = 5000
    ) -> PlanStep:
        """Create a plan step with estimates."""
        # Handle None tool
        if tool is None:
            tool = "unknown"
        
        # Get tool info for better estimates
        tool_spec = self.tool_registry.get_tool(tool)
        if tool_spec:
            estimated_tokens = tool_spec.cost_estimate * 1000 if tool_spec.cost_estimate else estimated_tokens
            estimated_cost = tool_spec.cost_estimate
            estimated_latency_ms = tool_spec.latency_estimate_ms
        
        # Determine risk level
        risk_level = RiskLevel.LOW
        if tool and ("deploy" in tool or "shell" in tool or "write" in tool):
            risk_level = RiskLevel.MEDIUM
        if tool and ("delete" in tool or "rm" in str(args).lower()):
            risk_level = RiskLevel.HIGH
        
        return PlanStep(
            id=base_id,
            tool=tool,
            args=args,
            description=description,
            estimated_tokens=estimated_tokens,
            estimated_cost=estimated_cost,
            estimated_latency_ms=estimated_latency_ms,
            risk_level=risk_level
        )
    
    def _finalize_plan(self, goal: str, steps: List[PlanStep]) -> ExecutionPlan:
        """Finalize plan with totals and metadata."""
        plan_id = str(uuid.uuid4())[:12]
        
        # Calculate totals
        total_tokens = sum(s.estimated_tokens for s in steps)
        total_cost = sum(s.estimated_cost for s in steps)
        total_latency = sum(s.estimated_latency_ms for s in steps)
        
        # Determine overall risk
        risk_levels = [s.risk_level for s in steps]
        if RiskLevel.CRITICAL in risk_levels:
            overall_risk = RiskLevel.CRITICAL
        elif RiskLevel.HIGH in risk_levels:
            overall_risk = RiskLevel.HIGH
        elif RiskLevel.MEDIUM in risk_levels:
            overall_risk = RiskLevel.MEDIUM
        else:
            overall_risk = RiskLevel.LOW
        
        # Steps requiring approval
        requires_approval = [s.id for s in steps if s.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)]
        
        # Build dependency map
        dependencies = {s.id: s.depends_on for s in steps}
        
        return ExecutionPlan(
            id=plan_id,
            goal=goal,
            steps=steps,
            dependencies=dependencies,
            estimated_total_tokens=total_tokens,
            estimated_total_cost=total_cost,
            estimated_total_latency_ms=total_latency,
            risk_level=overall_risk,
            requires_approval=requires_approval
        )
    
    def _fix_plan(self, plan: ExecutionPlan, errors: List[str], context: PlanningContext) -> ExecutionPlan:
        """Attempt to fix common validation errors."""
        # Remove steps with invalid tools
        valid_steps = []
        for step in plan.steps:
            tool = self.tool_registry.get_tool(step.tool)
            if tool:
                valid_steps.append(step)
            else:
                logger.warning(f"Removing step {step.id} with invalid tool: {step.tool}")
        
        # If too many steps, truncate
        if len(valid_steps) > context.max_steps:
            valid_steps = valid_steps[:context.max_steps]
            # Re-link dependencies
            for i in range(1, len(valid_steps)):
                valid_steps[i].depends_on = [valid_steps[i-1].id]
        
        return self._finalize_plan(plan.goal, valid_steps)
    
    def refine_plan(
        self,
        plan: ExecutionPlan,
        feedback: str,
        context: Optional[PlanningContext] = None
    ) -> ExecutionPlan:
        """Refine a plan based on feedback."""
        # Create new goal incorporating feedback
        refined_goal = f"{plan.goal}\n\nFeedback to address: {feedback}"
        
        # Create new context with previous plan as history
        new_context = context or PlanningContext(goal=refined_goal)
        new_context.history = [{
            "plan": plan.to_dict(),
            "feedback": feedback
        }]
        
        return self.create_plan(refined_goal, new_context)
    
    def get_plan_template(self, task_type: str) -> Optional[ExecutionPlan]:
        """Get a plan template for a task type."""
        templates = {
            "coding": self._coding_template(),
            "analysis": self._analysis_template(),
            "deployment": self._deployment_template(),
            "research": self._research_template()
        }
        return templates.get(task_type)
    
    def _coding_template(self) -> ExecutionPlan:
        return ExecutionPlan(
            id="template_coding",
            goal="Implement a feature",
            steps=[
                PlanStep(id="1", tool="local_arm_read_file", args={"path": "requirements.md"}, description="Read requirements"),
                PlanStep(id="2", tool="local_arm_websearch", args={"query": "best practices"}, description="Research best practices"),
                PlanStep(id="3", tool="local_arm_write_file", args={"path": "implementation.py", "content": ""}, description="Write implementation"),
                PlanStep(id="4", tool="local_arm_shell", args={"command": "pytest"}, description="Run tests"),
            ],
            estimated_total_tokens=10000,
            estimated_total_cost=0.01,
            estimated_total_latency_ms=60000
        )
    
    def _analysis_template(self) -> ExecutionPlan:
        return ExecutionPlan(
            id="template_analysis",
            goal="Analyze codebase",
            steps=[
                PlanStep(id="1", tool="local_arm_shell", args={"command": "find . -name '*.py'"}, description="Find files"),
                PlanStep(id="2", tool="local_arm_read_file", args={"path": "main.py"}, description="Read main file"),
                PlanStep(id="3", tool="local_arm_write_file", args={"path": "analysis.md", "content": ""}, description="Write analysis"),
            ],
            estimated_total_tokens=5000,
            estimated_total_cost=0.005,
            estimated_total_latency_ms=30000
        )
    
    def _deployment_template(self) -> ExecutionPlan:
        return ExecutionPlan(
            id="template_deployment",
            goal="Deploy application",
            steps=[
                PlanStep(id="1", tool="local_arm_read_file", args={"path": "docker-compose.yml"}, description="Check config"),
                PlanStep(id="2", tool="local_arm_shell", args={"command": "docker compose build"}, description="Build"),
                PlanStep(id="3", tool="local_arm_shell", args={"command": "docker compose up -d"}, description="Deploy"),
            ],
            estimated_total_tokens=3000,
            estimated_total_cost=0.002,
            estimated_total_latency_ms=120000
        )
    
    def _research_template(self) -> ExecutionPlan:
        return ExecutionPlan(
            id="template_research",
            goal="Research topic",
            steps=[
                PlanStep(id="1", tool="local_arm_websearch", args={"query": "topic", "max_results": 10}, description="Web search"),
                PlanStep(id="2", tool="rag_query", args={"query": "topic", "top_k": 5}, description="Internal knowledge"),
                PlanStep(id="3", tool="local_arm_write_file", args={"path": "report.md", "content": ""}, description="Write report"),
            ],
            estimated_total_tokens=8000,
            estimated_total_cost=0.008,
            estimated_total_latency_ms=45000
        )


# Global planner instance
_default_planner: Optional[AutoPlanner] = None


def get_planner(
    tool_registry,
    reasoning_engine=None,
    memory=None,
    config=None
) -> AutoPlanner:
    """Get or create default planner."""
    global _default_planner
    if _default_planner is None:
        _default_planner = AutoPlanner(tool_registry, reasoning_engine, memory, config)
    return _default_planner


def reset_planner() -> None:
    """Reset default planner (for testing)."""
    global _default_planner
    _default_planner = None


# CLI for planner
def main():
    """CLI for planner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto Planner CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # plan command
    plan_parser = subparsers.add_parser('plan', help='Create a plan')
    plan_parser.add_argument('goal', help='Goal description')
    plan_parser.add_argument('--strategy', choices=[s.value for s in PlanningStrategy], default='least_to_most')
    plan_parser.add_argument('--files', nargs='*', help='Context files')
    plan_parser.add_argument('--max-steps', type=int, default=20)
    plan_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # validate command
    validate_parser = subparsers.add_parser('validate', help='Validate a plan')
    validate_parser.add_argument('plan_file', help='Plan JSON file')
    validate_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # template command
    template_parser = subparsers.add_parser('template', help='Get plan template')
    template_parser.add_argument('type', choices=['coding', 'analysis', 'deployment', 'research'])
    template_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    # Need tool registry for planner
    from .registry import get_registry
    registry = get_registry()
    asyncio.run(registry.discover_all())
    
    planner = get_planner(registry)
    
    if args.command == 'plan':
        context = PlanningContext(
            goal=args.goal,
            files=args.files or [],
            max_steps=args.max_steps
        )
        strategy = PlanningStrategy(args.strategy)
        plan = planner.create_plan(args.goal, context, strategy)
        
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
        else:
            print(f"Plan: {plan.id}")
            print(f"Goal: {plan.goal}")
            print(f"Steps: {len(plan.steps)}")
            print(f"Estimated tokens: {plan.estimated_total_tokens}")
            print(f"Estimated cost: ${plan.estimated_total_cost:.4f}")
            print(f"Risk level: {plan.risk_level.value}")
            print(f"Requires approval: {plan.requires_approval}")
            print()
            for step in plan.steps:
                deps = f" (depends on: {', '.join(step.depends_on)})" if step.depends_on else ""
                print(f"  {step.id}: {step.tool}{deps}")
                print(f"    {step.description}")
                print(f"    Tokens: {step.estimated_tokens}, Cost: ${step.estimated_cost:.4f}, Latency: {step.estimated_latency_ms}ms")
    
    elif args.command == 'validate':
        with open(args.plan_file) as f:
            plan_data = json.load(f)
        plan = ExecutionPlan.from_dict(plan_data)
        is_valid, errors = planner.validator.validate(plan)
        
        if args.json:
            print(json.dumps({"valid": is_valid, "errors": errors}, indent=2))
        else:
            if is_valid:
                print("Plan is valid!")
            else:
                print("Validation errors:")
                for err in errors:
                    print(f"  - {err}")
    
    elif args.command == 'template':
        template = planner.get_plan_template(args.type)
        if template:
            if args.json:
                print(json.dumps(template.to_dict(), indent=2))
            else:
                print(f"Template: {template.id}")
                for step in template.steps:
                    print(f"  {step.id}: {step.tool} - {step.description}")
        else:
            print(f"No template for type: {args.type}")


if __name__ == "__main__":
    import asyncio
    main()
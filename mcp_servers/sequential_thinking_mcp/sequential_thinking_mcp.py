#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sequential Thinking MCP Server - Step-by-step reasoning engine.
Tool:
- think_step_by_step: problem, max_steps?, mode? -> steps[]
"""
import sys
import os
import json
from typing import Dict, Any, List, Optional, Literal
from dataclasses import dataclass, asdict

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server


@dataclass
class ThinkingStep:
    """A single step in the reasoning chain."""
    step_number: int
    thought: str
    action: Optional[str] = None
    confidence: float = 0.0
    next_step_hint: Optional[str] = None


class SequentialThinkingServer(MCPServerBase):
    """Sequential thinking / step-by-step reasoning MCP server."""
    
    # Mode-specific prompts
    MODE_PROMPTS = {
        "decompose": """Break down the problem into clear, logical sub-problems.
Focus on identifying the core components and their relationships.
Each step should be a distinct sub-problem that can be solved independently.""",
        
        "plan": """Create a step-by-step action plan to solve the problem.
Each step should be an actionable task with clear deliverables.
Consider dependencies between steps and order them logically.""",
        
        "debug": """Systematically analyze the problem to find the root cause.
Each step should test a hypothesis or eliminate a possibility.
Focus on observable symptoms, potential causes, and verification steps.""",
        
        "analyze": """Analyze the problem from multiple angles.
Each step should explore a different aspect: constraints, trade-offs, alternatives, risks.
Build a comprehensive understanding before concluding."""
    }
    
    async def register_tools(self):
        @self.tool("think_step_by_step", "Perform step-by-step reasoning on a problem",
                   {"type": "object", "properties": {
                       "problem": {"type": "string", "description": "The problem to reason about"},
                       "max_steps": {"type": "integer", "description": "Maximum number of reasoning steps", "default": 10},
                       "mode": {"type": "string", "enum": ["decompose", "plan", "debug", "analyze"], "description": "Reasoning mode", "default": "analyze"}
                   }, "required": ["problem"]})
        async def think_step_by_step(args):
            problem = args.get("problem", "")
            max_steps = args.get("max_steps", 10)
            mode = args.get("mode", "analyze")
            
            if not problem:
                return {"error": "Problem cannot be empty"}
            
            if mode not in self.MODE_PROMPTS:
                mode = "analyze"
            
            # Generate reasoning steps
            steps = await self._generate_steps(problem, max_steps, mode)
            
            return {
                "problem": problem,
                "mode": mode,
                "steps": [asdict(step) for step in steps],
                "total_steps": len(steps)
            }
        
        @self.tool("continue_thinking", "Continue reasoning from previous steps",
                   {"type": "object", "properties": {
                       "previous_steps": {"type": "array", "items": {
                           "type": "object", "properties": {
                               "step_number": {"type": "integer"},
                               "thought": {"type": "string"},
                               "action": {"type": "string"},
                               "confidence": {"type": "number"},
                               "next_step_hint": {"type": "string"}
                           }
                       }, "description": "Previous reasoning steps"},
                       "problem": {"type": "string", "description": "Original problem"},
                       "max_additional_steps": {"type": "integer", "description": "Additional steps to generate", "default": 5},
                       "mode": {"type": "string", "enum": ["decompose", "plan", "debug", "analyze"], "default": "analyze"}
                   }, "required": ["previous_steps", "problem"]})
        async def continue_thinking(args):
            previous_steps = args.get("previous_steps", [])
            problem = args.get("problem", "")
            max_additional = args.get("max_additional_steps", 5)
            mode = args.get("mode", "analyze")
            
            if not previous_steps:
                return {"error": "No previous steps provided"}
            
            # Convert to ThinkingStep objects
            prev = [ThinkingStep(**s) for s in previous_steps]
            last_step = prev[-1].step_number
            
            # Generate continuation
            continuation = await self._generate_continuation(problem, prev, max_additional, mode)
            
            # Renumber steps
            for i, step in enumerate(continuation):
                step.step_number = last_step + i + 1
            
            return {
                "problem": problem,
                "mode": mode,
                "steps": [asdict(step) for step in continuation],
                "total_steps": len(continuation),
                "continued_from": last_step
            }
    
    async def _generate_steps(self, problem: str, max_steps: int, mode: str) -> List[ThinkingStep]:
        """Generate reasoning steps for a problem."""
        steps = []
        mode_prompt = self.MODE_PROMPTS.get(mode, self.MODE_PROMPTS["analyze"])
        
        # This is a simplified implementation - in production, this would call an LLM
        # For now, we generate structured reasoning based on the mode
        
        if mode == "decompose":
            steps = self._decompose_problem(problem, max_steps)
        elif mode == "plan":
            steps = self._create_plan(problem, max_steps)
        elif mode == "debug":
            steps = self._debug_problem(problem, max_steps)
        else:  # analyze
            steps = self._analyze_problem(problem, max_steps)
        
        return steps[:max_steps]
    
    async def _generate_continuation(self, problem: str, previous: List[ThinkingStep], 
                                     max_steps: int, mode: str) -> List[ThinkingStep]:
        """Generate continuation steps based on previous reasoning."""
        # Use the last step's hint to guide continuation
        last_hint = previous[-1].next_step_hint if previous else None
        
        # Generate new steps incorporating previous context
        if mode == "decompose":
            steps = self._decompose_continuation(problem, previous, max_steps, last_hint)
        elif mode == "plan":
            steps = self._plan_continuation(problem, previous, max_steps, last_hint)
        elif mode == "debug":
            steps = self._debug_continuation(problem, previous, max_steps, last_hint)
        else:
            steps = self._analyze_continuation(problem, previous, max_steps, last_hint)
        
        return steps[:max_steps]
    
    def _decompose_problem(self, problem: str, max_steps: int) -> List[ThinkingStep]:
        """Decompose problem into sub-problems."""
        steps = []
        
        # Step 1: Understand the problem
        steps.append(ThinkingStep(
            step_number=1,
            thought=f"Understanding the core problem: {problem}",
            action="Identify key components and requirements",
            confidence=0.9,
            next_step_hint="Break down into functional areas"
        ))
        
        # Step 2: Identify components
        steps.append(ThinkingStep(
            step_number=2,
            thought="Identifying major functional components",
            action="List all distinct capabilities needed",
            confidence=0.85,
            next_step_hint="Analyze dependencies between components"
        ))
        
        # Step 3: Dependencies
        steps.append(ThinkingStep(
            step_number=3,
            thought="Analyzing dependencies and interactions between components",
            action="Map component relationships and data flow",
            confidence=0.8,
            next_step_hint="Define interfaces and contracts"
        ))
        
        # Step 4: Interfaces
        steps.append(ThinkingStep(
            step_number=4,
            thought="Defining clear interfaces between components",
            action="Specify inputs, outputs, and contracts for each component",
            confidence=0.85,
            next_step_hint="Identify shared utilities and cross-cutting concerns"
        ))
        
        # Step 5: Cross-cutting
        steps.append(ThinkingStep(
            step_number=5,
            thought="Identifying cross-cutting concerns (logging, auth, config, errors)",
            action="Extract shared utilities and infrastructure",
            confidence=0.8,
            next_step_hint="Prioritize implementation order"
        ))
        
        return steps
    
    def _create_plan(self, problem: str, max_steps: int) -> List[ThinkingStep]:
        """Create actionable implementation plan."""
        steps = []
        
        steps.append(ThinkingStep(
            step_number=1,
            thought=f"Analyzing requirements for: {problem}",
            action="Gather and clarify all requirements",
            confidence=0.9,
            next_step_hint="Design high-level architecture"
        ))
        
        steps.append(ThinkingStep(
            step_number=2,
            thought="Designing high-level system architecture",
            action="Create architecture diagram with components and data flow",
            confidence=0.85,
            next_step_hint="Break down into implementation tasks"
        ))
        
        steps.append(ThinkingStep(
            step_number=3,
            thought="Breaking down into concrete implementation tasks",
            action="Create task list with estimates and dependencies",
            confidence=0.8,
            next_step_hint="Prioritize tasks and identify quick wins"
        ))
        
        steps.append(ThinkingStep(
            step_number=4,
            thought="Prioritizing tasks and identifying quick wins",
            action="Order tasks by dependency and impact",
            confidence=0.85,
            next_step_hint="Define acceptance criteria for each task"
        ))
        
        steps.append(ThinkingStep(
            step_number=5,
            thought="Defining acceptance criteria and test strategy",
            action="Write test cases and success criteria per task",
            confidence=0.8,
            next_step_hint="Set up development environment and CI"
        ))
        
        return steps
    
    def _debug_problem(self, problem: str, max_steps: int) -> List[ThinkingStep]:
        """Debug a problem systematically."""
        steps = []
        
        steps.append(ThinkingStep(
            step_number=1,
            thought=f"Gathering symptoms for: {problem}",
            action="Collect error messages, logs, and reproduction steps",
            confidence=0.9,
            next_step_hint="Form hypotheses about root causes"
        ))
        
        steps.append(ThinkingStep(
            step_number=2,
            thought="Formulating hypotheses about potential root causes",
            action="List possible causes ordered by likelihood",
            confidence=0.75,
            next_step_hint="Design tests to validate/invalidate each hypothesis"
        ))
        
        steps.append(ThinkingStep(
            step_number=3,
            thought="Designing tests to isolate the root cause",
            action="Create minimal reproduction cases for each hypothesis",
            confidence=0.8,
            next_step_hint="Execute tests and observe results"
        ))
        
        steps.append(ThinkingStep(
            step_number=4,
            thought="Executing tests and analyzing results",
            action="Run reproduction cases, check logs, compare behavior",
            confidence=0.85,
            next_step_hint="Identify the confirmed root cause"
        ))
        
        steps.append(ThinkingStep(
            step_number=5,
            thought="Identifying the confirmed root cause",
            action="Document the root cause and contributing factors",
            confidence=0.9,
            next_step_hint="Develop and verify the fix"
        ))
        
        return steps
    
    def _analyze_problem(self, problem: str, max_steps: int) -> List[ThinkingStep]:
        """Analyze problem from multiple angles."""
        steps = []
        
        steps.append(ThinkingStep(
            step_number=1,
            thought=f"Framing the problem: {problem}",
            action="Define the problem statement, scope, and success criteria",
            confidence=0.9,
            next_step_hint="Explore constraints and requirements"
        ))
        
        steps.append(ThinkingStep(
            step_number=2,
            thought="Exploring constraints and hard requirements",
            action="List technical, business, and regulatory constraints",
            confidence=0.85,
            next_step_hint="Identify alternative approaches"
        ))
        
        steps.append(ThinkingStep(
            step_number=3,
            thought="Identifying alternative approaches and trade-offs",
            action="Compare options: build vs buy, patterns, technologies",
            confidence=0.8,
            next_step_hint="Analyze risks and mitigation strategies"
        ))
        
        steps.append(ThinkingStep(
            step_number=4,
            thought="Analyzing risks and mitigation strategies",
            action="Assess technical debt, scalability, maintenance burden",
            confidence=0.85,
            next_step_hint="Formulate recommendation with rationale"
        ))
        
        steps.append(ThinkingStep(
            step_number=5,
            thought="Formulating recommendation with clear rationale",
            action="Document recommended approach with pros/cons",
            confidence=0.9,
            next_step_hint="Create implementation roadmap"
        ))
        
        return steps
    
    def _decompose_continuation(self, problem: str, previous: List[ThinkingStep], 
                                 max_steps: int, hint: str) -> List[ThinkingStep]:
        steps = []
        base = len(previous)
        
        steps.append(ThinkingStep(
            step_number=base + 1,
            thought=f"Continuing decomposition: {hint or 'further breakdown'}",
            action="Identify additional sub-components and edge cases",
            confidence=0.75,
            next_step_hint="Detail data models and state management"
        ))
        
        steps.append(ThinkingStep(
            step_number=base + 2,
            thought="Detailing data models and state management per component",
            action="Define schemas, state transitions, and persistence",
            confidence=0.8,
            next_step_hint="Define error handling and validation strategies"
        ))
        
        return steps
    
    def _plan_continuation(self, problem: str, previous: List[ThinkingStep],
                           max_steps: int, hint: str) -> List[ThinkingStep]:
        steps = []
        base = len(previous)
        
        steps.append(ThinkingStep(
            step_number=base + 1,
            thought=f"Continuing planning: {hint or 'detailed task breakdown'}",
            action="Break down remaining tasks into smaller units",
            confidence=0.8,
            next_step_hint="Estimate effort and assign ownership"
        ))
        
        steps.append(ThinkingStep(
            step_number=base + 2,
            thought="Estimating effort and identifying resource needs",
            action="Add time estimates, skill requirements, and blockers",
            confidence=0.75,
            next_step_hint="Create sprint/milestone plan"
        ))
        
        return steps
    
    def _debug_continuation(self, problem: str, previous: List[ThinkingStep],
                            max_steps: int, hint: str) -> List[ThinkingStep]:
        steps = []
        base = len(previous)
        
        steps.append(ThinkingStep(
            step_number=base + 1,
            thought=f"Continuing debug: {hint or 'develop and test fix'}",
            action="Implement minimal fix for confirmed root cause",
            confidence=0.85,
            next_step_hint="Verify fix resolves issue without regressions"
        ))
        
        steps.append(ThinkingStep(
            step_number=base + 2,
            thought="Verifying fix and checking for regressions",
            action="Run full test suite, check edge cases, monitor production",
            confidence=0.9,
            next_step_hint="Document lessons learned and preventive measures"
        ))
        
        return steps
    
    def _analyze_continuation(self, problem: str, previous: List[ThinkingStep],
                              max_steps: int, hint: str) -> List[ThinkingStep]:
        steps = []
        base = len(previous)
        
        steps.append(ThinkingStep(
            step_number=base + 1,
            thought=f"Continuing analysis: {hint or 'implementation roadmap'}",
            action="Create phased implementation plan with milestones",
            confidence=0.8,
            next_step_hint="Define success metrics and monitoring"
        ))
        
        steps.append(ThinkingStep(
            step_number=base + 2,
            thought="Defining success metrics and monitoring strategy",
            action="Specify KPIs, alerts, and rollback criteria",
            confidence=0.85,
            next_step_hint="Present findings to stakeholders"
        ))
        
        return steps
    
    async def register_resources(self):
        @self.resource("sequential_thinking://modes", "modes", "Available reasoning modes", "application/json")
        async def modes_resource(args):
            return json.dumps({
                "modes": list(self.MODE_PROMPTS.keys()),
                "descriptions": {
                    "decompose": "Break problem into independent sub-problems",
                    "plan": "Create actionable implementation plan",
                    "debug": "Systematically find root cause",
                    "analyze": "Multi-angle analysis with trade-offs"
                }
            }, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    
    server = SequentialThinkingServer(
        name="sequential-thinking-mcp",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    import asyncio
    asyncio.run(run_server(server))
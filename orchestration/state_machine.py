"""
P5-T8: State Machine - Cyclic Graph Workflow

Implements a flexible state machine for workflow orchestration:
- Nodes, edges, conditions
- Checkpoints and human-in-the-loop
- Visualization via Mermaid diagrams
- Cyclic graph support with cycle detection
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import defaultdict
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class NodeType(Enum):
    """Types of nodes"""
    START = "start"
    END = "end"
    TASK = "task"
    DECISION = "decision"
    PARALLEL = "parallel"
    JOIN = "join"
    HUMAN = "human"          # Human-in-the-loop
    CHECKPOINT = "checkpoint"  # Save state
    SUBGRAPH = "subgraph"    # Nested state machine


class EdgeType(Enum):
    """Types of edges"""
    NORMAL = "normal"
    CONDITIONAL = "conditional"
    DEFAULT = "default"      # Fallback edge


@dataclass
class State:
    """Workflow state"""
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    checkpoints: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any):
        self.data[key] = value

    def update(self, data: Dict[str, Any]):
        self.data.update(data)

    def snapshot(self) -> Dict[str, Any]:
        """Create a snapshot of current state"""
        return {
            "data": self.data.copy(),
            "metadata": self.metadata.copy(),
            "timestamp": time.time(),
        }

    def restore(self, snapshot: Dict[str, Any]):
        """Restore from snapshot"""
        self.data = snapshot.get("data", {}).copy()
        self.metadata = snapshot.get("metadata", {}).copy()


@dataclass
class Node:
    """Workflow node"""
    id: str
    name: str
    type: NodeType
    handler: Optional[Callable[[State], Any]] = None  # Async function
    condition: Optional[Callable[[State], bool]] = None  # For decision nodes
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # For parallel/join nodes
    branches: List[str] = field(default_factory=list)  # Node IDs for parallel
    join_condition: str = "all"  # "all", "any", "majority"

    # For human-in-the-loop
    human_prompt: Optional[str] = None
    human_options: List[str] = field(default_factory=list)
    human_timeout: float = 300.0  # 5 minutes

    # For checkpoint
    checkpoint_name: Optional[str] = None

    # For subgraph
    subgraph: Optional['StateMachine'] = None


@dataclass
class Edge:
    """Workflow edge"""
    id: str
    source: str
    target: str
    type: EdgeType = EdgeType.NORMAL
    condition: Optional[Callable[[State], bool]] = None
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Checkpoint:
    """Execution checkpoint"""
    id: str
    node_id: str
    state_snapshot: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Transition:
    """State transition record"""
    from_node: str
    to_node: str
    timestamp: float = field(default_factory=time.time)
    success: bool = True
    error: Optional[str] = None
    duration_ms: float = 0.0


@dataclass
class ExecutionResult:
    """Result of state machine execution"""
    success: bool
    final_state: State
    final_node: str
    transitions: List[Transition]
    checkpoints: List[Checkpoint]
    total_time_ms: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class StateMachine:
    """
    Flexible state machine for workflow orchestration.
    Supports cyclic graphs, checkpoints, human-in-the-loop, and visualization.
    """

    def __init__(
        self,
        name: str,
        initial_state: Optional[State] = None,
        max_cycles: int = 100,
        cycle_detection: bool = True,
        on_transition: Optional[Callable[[Transition], Any]] = None,
        on_checkpoint: Optional[Callable[[Checkpoint], Any]] = None,
        on_human_input: Optional[Callable[[str, List[str]], Any]] = None,
    ):
        self.name = name
        self.initial_state = initial_state or State()
        self.max_cycles = max_cycles
        self.cycle_detection = cycle_detection
        self.on_transition = on_transition
        self.on_checkpoint = on_checkpoint
        self.on_human_input = on_human_input

        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, List[Edge]] = defaultdict(list)  # source -> edges
        self.reverse_edges: Dict[str, List[Edge]] = defaultdict(list)  # target -> edges
        self.start_node: Optional[str] = None
        self.end_nodes: Set[str] = set()

        # Execution tracking
        self.current_state = self.initial_state
        self.current_node: Optional[str] = None
        self.cycle_count = 0
        self.visit_counts: Dict[str, int] = defaultdict(int)

    def add_node(self, node: Node) -> 'StateMachine':
        """Add a node to the graph"""
        self.nodes[node.id] = node

        if node.type == NodeType.START:
            self.start_node = node.id
        elif node.type == NodeType.END:
            self.end_nodes.add(node.id)

        return self

    def add_edge(
        self,
        source: str,
        target: str,
        condition: Optional[Callable[[State], bool]] = None,
        edge_type: EdgeType = EdgeType.NORMAL,
        priority: int = 0,
    ) -> 'StateMachine':
        """Add an edge between nodes"""
        edge_id = f"{source}->{target}"
        edge = Edge(
            id=edge_id,
            source=source,
            target=target,
            type=edge_type,
            condition=condition,
            priority=priority,
        )
        self.edges[source].append(edge)
        self.reverse_edges[target].append(edge)

        # Sort edges by priority
        self.edges[source].sort(key=lambda e: -e.priority)

        return self

    def add_conditional_edges(
        self,
        source: str,
        conditions: Dict[Callable[[State], bool], str],
        default: Optional[str] = None,
    ) -> 'StateMachine':
        """Add multiple conditional edges from a decision node"""
        for i, (condition, target) in enumerate(conditions.items()):
            self.add_edge(source, target, condition, EdgeType.CONDITIONAL, priority=10 - i)

        if default:
            self.add_edge(source, default, None, EdgeType.DEFAULT, priority=0)

        return self

    def set_start(self, node_id: str):
        """Set start node"""
        if node_id in self.nodes:
            self.nodes[node_id].type = NodeType.START
            self.start_node = node_id

    def add_end(self, node_id: str):
        """Add end node"""
        if node_id in self.nodes:
            self.nodes[node_id].type = NodeType.END
            self.end_nodes.add(node_id)

    def validate(self) -> List[str]:
        """Validate the state machine, return list of issues"""
        issues = []

        if not self.start_node:
            issues.append("No start node defined")

        if not self.end_nodes:
            issues.append("No end nodes defined")

        # Check reachability
        reachable = self._get_reachable_nodes()
        for node_id in self.nodes:
            if node_id not in reachable:
                issues.append(f"Node '{node_id}' is not reachable from start")

        # Check for dead ends (non-end nodes with no outgoing edges)
        for node_id, node in self.nodes.items():
            if node.type not in (NodeType.END, NodeType.CHECKPOINT) and node_id not in self.edges:
                issues.append(f"Node '{node_id}' has no outgoing edges")

        return issues

    def _get_reachable_nodes(self) -> Set[str]:
        """Get all nodes reachable from start"""
        if not self.start_node:
            return set()

        reachable = set()
        stack = [self.start_node]

        while stack:
            node = stack.pop()
            if node in reachable:
                continue
            reachable.add(node)
            for edge in self.edges.get(node, []):
                stack.append(edge.target)

        return reachable

    async def execute(
        self,
        initial_data: Optional[Dict[str, Any]] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> ExecutionResult:
        """Execute the state machine"""
        start_time = time.time()
        self.current_state = self.initial_state

        if initial_data:
            self.current_state.update(initial_data)

        # Restore from checkpoint if provided
        if resume_from_checkpoint:
            checkpoint_data = self.current_state.checkpoints.get(resume_from_checkpoint)
            if checkpoint_data:
                self.current_state.restore(checkpoint_data)
                self.current_node = checkpoint_data.get("node_id", self.start_node)
            else:
                self.current_node = self.start_node
        else:
            self.current_node = self.start_node

        transitions = []
        checkpoints = []
        self.cycle_count = 0
        self.visit_counts = defaultdict(int)

        while self.current_node:
            # Cycle detection
            if self.cycle_detection:
                self.visit_counts[self.current_node] += 1
                if self.visit_counts[self.current_node] > self.max_cycles:
                    return ExecutionResult(
                        success=False,
                        final_state=self.current_state,
                        final_node=self.current_node,
                        transitions=transitions,
                        checkpoints=checkpoints,
                        total_time_ms=(time.time() - start_time) * 1000,
                        error=f"Max cycles exceeded at node '{self.current_node}'",
                    )

            # Execute current node
            node = self.nodes[self.current_node]
            next_node = await self._execute_node(node, transitions, checkpoints)

            if next_node is None:
                # Reached end or error
                break

            self.current_node = next_node

        total_time = (time.time() - start_time) * 1000
        success = self.current_node in self.end_nodes

        return ExecutionResult(
            success=success,
            final_state=self.current_state,
            final_node=self.current_node or "",
            transitions=transitions,
            checkpoints=checkpoints,
            total_time_ms=total_time,
            error=None if success else f"Stopped at non-end node: {self.current_node}",
        )

    async def _execute_node(
        self,
        node: Node,
        transitions: List[Transition],
        checkpoints: List[Checkpoint],
    ) -> Optional[str]:
        """Execute a single node and return next node"""
        node_start = time.time()

        try:
            if node.type == NodeType.START:
                pass  # Just transition

            elif node.type == NodeType.TASK:
                if node.handler:
                    if asyncio.iscoroutinefunction(node.handler):
                        await node.handler(self.current_state)
                    else:
                        node.handler(self.current_state)

            elif node.type == NodeType.DECISION:
                # Decision nodes just evaluate conditions on edges
                pass

            elif node.type == NodeType.PARALLEL:
                # Execute all branches in parallel
                await self._execute_parallel(node)

            elif node.type == NodeType.JOIN:
                # Wait for all branches (handled by parallel)
                pass

            elif node.type == NodeType.HUMAN:
                await self._execute_human(node)

            elif node.type == NodeType.CHECKPOINT:
                await self._execute_checkpoint(node, checkpoints)

            elif node.type == NodeType.SUBGRAPH:
                await self._execute_subgraph(node)

            elif node.type == NodeType.END:
                return None  # End execution

        except Exception as e:
            logger.error(f"Node {node.id} failed: {e}")
            # Record failed transition
            transitions.append(Transition(
                from_node=node.id,
                to_node="error",
                success=False,
                error=str(e),
                duration_ms=(time.time() - node_start) * 1000,
            ))
            return None

        # Determine next node via edges
        next_node = self._evaluate_edges(node)

        # Record transition
        transitions.append(Transition(
            from_node=node.id,
            to_node=next_node or "end",
            success=True,
            duration_ms=(time.time() - node_start) * 1000,
        ))

        if self.on_transition:
            await self.on_transition(transitions[-1]) if asyncio.iscoroutinefunction(self.on_transition) else self.on_transition(transitions[-1])

        return next_node

    def _evaluate_edges(self, node: Node) -> Optional[str]:
        """Evaluate outgoing edges to find next node"""
        for edge in self.edges.get(node.id, []):
            if edge.condition is None or edge.condition(self.current_state):
                return edge.target

        return None  # No matching edge

    async def _execute_parallel(self, node: Node):
        """Execute parallel branches"""
        if not node.branches:
            return

        # Create sub-state machines for each branch
        tasks = []
        for branch_id in node.branches:
            if branch_id in self.nodes:
                branch_node = self.nodes[branch_id]
                # Execute branch (simplified - in production, use separate state)
                if branch_node.handler:
                    if asyncio.iscoroutinefunction(branch_node.handler):
                        tasks.append(branch_node.handler(self.current_state))
                    else:
                        branch_node.handler(self.current_state)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute_human(self, node: Node):
        """Execute human-in-the-loop node"""
        if self.on_human_input:
            # Callback to get human input
            if node.human_options:
                result = await self.on_human_input(node.human_prompt or "Choose an option:", node.human_options)
            else:
                result = await self.on_human_input(node.human_prompt or "Provide input:", [])

            self.current_state.set("human_input", result)
            self.current_state.set(f"human_input_{node.id}", result)
        else:
            # Simulate human input for testing
            await asyncio.sleep(0.1)
            self.current_state.set("human_input", "auto_approved")
            self.current_state.set(f"human_input_{node.id}", "auto_approved")

    async def _execute_checkpoint(self, node: Node, checkpoints: List[Checkpoint]):
        """Create a checkpoint"""
        checkpoint_id = node.checkpoint_name or f"checkpoint_{node.id}_{int(time.time())}"
        snapshot = self.current_state.snapshot()
        snapshot["node_id"] = node.id

        checkpoint = Checkpoint(
            id=checkpoint_id,
            node_id=node.id,
            state_snapshot=snapshot,
        )

        self.current_state.checkpoints[checkpoint_id] = snapshot
        checkpoints.append(checkpoint)

        if self.on_checkpoint:
            await self.on_checkpoint(checkpoint) if asyncio.iscoroutinefunction(self.on_checkpoint) else self.on_checkpoint(checkpoint)

    async def _execute_subgraph(self, node: Node):
        """Execute nested subgraph"""
        if node.subgraph:
            result = await node.subgraph.execute(self.current_state.data)
            # Merge subgraph state
            self.current_state.update(result.final_state.data)
            self.current_state.checkpoints.update(result.final_state.checkpoints)

    def to_mermaid(self) -> str:
        """Generate Mermaid diagram for visualization"""
        lines = ["```mermaid", "graph TD"]

        # Nodes
        for node in self.nodes.values():
            shape = self._get_mermaid_shape(node.type)
            label = node.name.replace('"', '\\"')
            lines.append(f'    {node.id}{shape["start"]}"{label}"{shape["end"]}')

        # Edges
        for edge_list in self.edges.values():
            for edge in edge_list:
                style = self._get_mermaid_edge_style(edge.type)
                label = ""
                if edge.condition:
                    label = "|condition|"
                lines.append(f'    {edge.source} -->{style}{label} {edge.target}')

        lines.append("```")
        return "\n".join(lines)

    def _get_mermaid_shape(self, node_type: NodeType) -> Dict[str, str]:
        """Get Mermaid shape for node type"""
        shapes = {
            NodeType.START: {"start": "((", "end": "))"},
            NodeType.END: {"start": "((", "end": "))"},
            NodeType.TASK: {"start": "[", "end": "]"},
            NodeType.DECISION: {"start": "{", "end": "}"},
            NodeType.PARALLEL: {"start": "[[", "end": "]]"},
            NodeType.JOIN: {"start": "[[", "end": "]]"},
            NodeType.HUMAN: {"start": "([", "end": "])"},
            NodeType.CHECKPOINT: {"start": "[(", "end": ")]"},
            NodeType.SUBGRAPH: {"start": "[[", "end": "]]"},
        }
        return shapes.get(node_type, {"start": "[", "end": "]"})

    def _get_mermaid_edge_style(self, edge_type: EdgeType) -> str:
        """Get Mermaid edge style"""
        styles = {
            EdgeType.NORMAL: "",
            EdgeType.CONDITIONAL: " -.-",
            EdgeType.DEFAULT: " -.->",
        }
        return styles.get(edge_type, "")

    def get_execution_graph(self) -> Dict[str, Any]:
        """Get graph representation for debugging"""
        return {
            "nodes": {
                n.id: {
                    "name": n.name,
                    "type": n.type.value,
                    "config": n.config,
                }
                for n in self.nodes.values()
            },
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "type": e.type.value,
                    "has_condition": e.condition is not None,
                }
                for edges in self.edges.values()
                for e in edges
            ],
            "start": self.start_node,
            "ends": list(self.end_nodes),
        }

    def execute_sync(self, initial_data: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Synchronous wrapper"""
        return asyncio.run(self.execute(initial_data))


class WorkflowBuilder:
    """Fluent builder for state machines"""

    def __init__(self, name: str):
        self.machine = StateMachine(name)

    def start(self, node_id: str, name: str, handler: Optional[Callable] = None) -> 'WorkflowBuilder':
        """Add start node"""
        node = Node(id=node_id, name=name, type=NodeType.START, handler=handler)
        self.machine.add_node(node)
        self.machine.set_start(node_id)
        return self

    def task(self, node_id: str, name: str, handler: Callable[[State], Any]) -> 'WorkflowBuilder':
        """Add task node"""
        node = Node(id=node_id, name=name, type=NodeType.TASK, handler=handler)
        self.machine.add_node(node)
        return self

    def decision(self, node_id: str, name: str, condition: Callable[[State], bool]) -> 'WorkflowBuilder':
        """Add decision node"""
        node = Node(id=node_id, name=name, type=NodeType.DECISION, condition=condition)
        self.machine.add_node(node)
        return self

    def human(self, node_id: str, name: str, prompt: str, options: List[str] = None) -> 'WorkflowBuilder':
        """Add human-in-the-loop node"""
        node = Node(
            id=node_id,
            name=name,
            type=NodeType.HUMAN,
            human_prompt=prompt,
            human_options=options or [],
        )
        self.machine.add_node(node)
        return self

    def checkpoint(self, node_id: str, name: str, checkpoint_name: str = None) -> 'WorkflowBuilder':
        """Add checkpoint node"""
        node = Node(
            id=node_id,
            name=name,
            type=NodeType.CHECKPOINT,
            checkpoint_name=checkpoint_name or f"checkpoint_{node_id}",
        )
        self.machine.add_node(node)
        return self

    def end(self, node_id: str, name: str) -> 'WorkflowBuilder':
        """Add end node"""
        node = Node(id=node_id, name=name, type=NodeType.END)
        self.machine.add_node(node)
        self.machine.add_end(node_id)
        return self

    def edge(self, source: str, target: str, condition: Callable[[State], bool] = None) -> 'WorkflowBuilder':
        """Add edge"""
        self.machine.add_edge(source, target, condition)
        return self

    def branch(self, source: str, conditions: Dict[Callable[[State], bool], str], default: str = None) -> 'WorkflowBuilder':
        """Add conditional branches"""
        self.machine.add_conditional_edges(source, conditions, default)
        return self

    def build(self) -> StateMachine:
        """Build the state machine"""
        issues = self.machine.validate()
        if issues:
            logger.warning(f"State machine validation issues: {issues}")
        return self.machine


# Example usage pattern
async def example_workflow():
    """Example of building and executing a workflow"""
    builder = WorkflowBuilder("example")

    # Define workflow
    machine = (builder
        .start("start", "Start")
        .task("analyze", "Analyze Input", lambda s: s.set("analysis", "done"))
        .decision("decide", "Decide Path", lambda s: s.get("analysis") == "done")
        .task("path_a", "Path A", lambda s: s.set("result", "A"))
        .task("path_b", "Path B", lambda s: s.set("result", "B"))
        .checkpoint("checkpoint", "Save Progress", "after_decision")
        .human("review", "Human Review", "Approve result?", ["approve", "reject"])
        .task("finalize", "Finalize", lambda s: s.set("final", True))
        .end("end", "End")
        .edge("start", "analyze")
        .edge("analyze", "decide")
        .branch("decide", {
            lambda s: s.get("priority") == "high": "path_a",
            lambda s: s.get("priority") == "low": "path_b",
        }, default="path_b")
        .edge("path_a", "checkpoint")
        .edge("path_b", "checkpoint")
        .edge("checkpoint", "review")
        .branch("review", {
            lambda s: s.get("human_input") == "approve": "finalize",
        }, default="analyze")  # Loop back on reject
        .edge("finalize", "end")
        .build()
    )

    # Execute
    result = await machine.execute({"priority": "high"})
    print(f"Success: {result.success}")
    print(f"Final node: {result.final_node}")
    print(f"Transitions: {len(result.transitions)}")

    # Visualize
    print(machine.to_mermaid())

    return result
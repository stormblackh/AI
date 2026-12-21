"""
Graph-of-Thoughts Engine - P3-T7

DAG reasoning with multi-path merging and shared sub-thoughts.
Implements Graph-of-Thoughts for complex reasoning with shared computations.

Based on Besta et al. (2023) "Graph of Thoughts: Solving Elaborate Problems with Large Language Models"
"""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)


@dataclass(slots=True)
class GoTNode:
    """A node in the Graph-of-Thoughts (a thought)."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: str = ""
    thought_type: str = "reasoning"  # reasoning, aggregation, transformation, scoring
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    _content_hash: str = field(init=False, default="")

    def __post_init__(self):
        self._content_hash = hashlib.md5(self.content.encode()).hexdigest()[:12]

    @property
    def content_hash(self) -> str:
        return self._content_hash

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "content": self.content,
            "thought_type": self.thought_type,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "content_hash": self.content_hash,
        }


@dataclass(slots=True)
class GoTEdge:
    """A directed edge in the Graph-of-Thoughts (dependency)."""

    source_id: str
    target_id: str
    edge_type: str = "depends_on"  # depends_on, transforms, aggregates, scores
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class GoTGraph:
    """Graph-of-Thoughts DAG structure."""

    def __init__(self):
        self.nodes: dict[str, GoTNode] = {}
        self.edges: list[GoTEdge] = []
        self.adjacency: dict[str, set[str]] = defaultdict(set)
        self.reverse_adjacency: dict[str, set[str]] = defaultdict(set)
        self.content_to_node: dict[str, str] = {}  # content_hash -> node_id

    def add_node(self, node: GoTNode) -> str:
        """Add a node, return existing node_id if duplicate content."""
        # Check for duplicate content (shared sub-thoughts)
        if node.content_hash in self.content_to_node:
            existing_id = self.content_to_node[node.content_hash]
            existing_node = self.nodes[existing_id]
            # Merge metadata
            existing_node.metadata.update(node.metadata)
            existing_node.confidence = max(existing_node.confidence, node.confidence)
            return existing_id

        self.nodes[node.node_id] = node
        self.content_to_node[node.content_hash] = node.node_id
        return node.node_id

    def add_edge(self, source_id: str, target_id: str, edge_type: str = "depends_on", weight: float = 1.0) -> None:
        """Add a directed edge."""
        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError("Both nodes must exist in graph")

        edge = GoTEdge(source_id, target_id, edge_type, weight)
        self.edges.append(edge)
        self.adjacency[source_id].add(target_id)
        self.reverse_adjacency[target_id].add(source_id)

    def get_predecessors(self, node_id: str) -> list[GoTNode]:
        """Get all predecessor nodes."""
        return [self.nodes[pid] for pid in self.reverse_adjacency.get(node_id, [])]

    def get_successors(self, node_id: str) -> list[GoTNode]:
        """Get all successor nodes."""
        return [self.nodes[sid] for sid in self.adjacency.get(node_id, [])]

    def get_roots(self) -> list[GoTNode]:
        """Get nodes with no predecessors (entry points)."""
        return [n for n in self.nodes.values() if not self.reverse_adjacency.get(n.node_id)]

    def get_leaves(self) -> list[GoTNode]:
        """Get nodes with no successors (exit points)."""
        return [n for n in self.nodes.values() if not self.adjacency.get(n.node_id)]

    def topological_sort(self) -> list[str]:
        """Return nodes in topological order."""
        # Kahn's algorithm
        in_degree = {nid: len(self.reverse_adjacency.get(nid, [])) for nid in self.nodes}
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result = []

        while queue:
            nid = queue.pop(0)
            result.append(nid)
            for succ in self.adjacency.get(nid, []):
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

        if len(result) != len(self.nodes):
            raise ValueError("Graph has cycles")

        return result

    def merge_identical_thoughts(self) -> int:
        """Merge nodes with identical content hashes. Returns count of merges."""
        merged = 0
        hash_to_ids: dict[str, list[str]] = defaultdict(list)

        for nid, node in self.nodes.items():
            hash_to_ids[node.content_hash].append(nid)

        for hash_val, ids in hash_to_ids.items():
            if len(ids) > 1:
                # Keep first, merge others into it
                keep_id = ids[0]
                keep_node = self.nodes[keep_id]

                for merge_id in ids[1:]:
                    merge_node = self.nodes[merge_id]
                    # Redirect edges
                    for pred_id in list(self.reverse_adjacency.get(merge_id, [])):
                        self.add_edge(pred_id, keep_id)
                    for succ_id in list(self.adjacency.get(merge_id, [])):
                        self.add_edge(keep_id, succ_id)
                    # Merge metadata
                    keep_node.metadata.update(merge_node.metadata)
                    keep_node.confidence = max(keep_node.confidence, merge_node.confidence)
                    # Remove merged node
                    del self.nodes[merge_id]
                    merged += 1

        # Rebuild content_to_node
        self.content_to_node = {n.content_hash: nid for nid, n in self.nodes.items()}
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "edges": [
                {
                    "source": e.source_id,
                    "target": e.target_id,
                    "type": e.edge_type,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }


class GoTEngine(ReasoningEngine):
    """
    Graph-of-Thoughts reasoning engine.

    Features:
    - DAG-based reasoning (not just tree)
    - Multi-path merging for shared sub-thoughts
    - Automatic deduplication of identical thoughts
    - Flexible thought types: reasoning, aggregation, transformation, scoring
    - Topological execution order
    """

    DEFAULT_THOUGHT_TYPES = {
        "reasoning": "Generate a reasoning step",
        "aggregation": "Combine multiple thoughts into a synthesis",
        "transformation": "Transform a thought into a different representation",
        "scoring": "Evaluate the quality/correctness of a thought",
    }

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_nodes: int = 50,
        max_depth: int = 10,
        auto_merge: bool = True,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.auto_merge = auto_merge
        self.llm_client = llm_client
        self.graph = GoTGraph()

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Build and execute Graph-of-Thoughts."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace
        self.graph = GoTGraph()  # Reset graph

        # Phase 1: Initialize with problem understanding
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={"phase": "initialization"},
            confidence=1.0,
            metadata={"got_phase": "init"},
        )

        # Create root node
        root = GoTNode(
            content=f"Problem: {problem}",
            thought_type="reasoning",
            confidence=1.0,
            metadata={"role": "root", "problem": problem},
        )
        root_id = self.graph.add_node(root)

        # Phase 2: Generate initial reasoning thoughts
        self._generate_initial_thoughts(problem, context, root_id)

        # Phase 3: Iterative expansion and aggregation
        self._expand_graph(problem, context)

        # Phase 4: Merge identical sub-thoughts
        if self.auto_merge:
            merged = self.graph.merge_identical_thoughts()
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"nodes_before_merge": len(self.graph.nodes) + merged},
                output_data={"merged_count": merged, "nodes_after_merge": len(self.graph.nodes)},
                confidence=0.9,
                metadata={"got_phase": "merge"},
            )

        # Phase 5: Score and select best path
        best_leaf = self._score_and_select(problem)

        # Phase 6: Extract final answer
        if best_leaf:
            trace.final_answer = self._extract_answer(best_leaf, problem)
            trace.status = TraceStatus.COMPLETED
        else:
            trace.final_answer = "No solution derived from graph"
            trace.status = TraceStatus.FAILED

        # Log graph structure
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data=self.graph.to_dict(),
            confidence=0.8,
            metadata={"got_phase": "graph_complete"},
        )

        self._save_trace(trace)
        return trace

    def _generate_initial_thoughts(self, problem: str, context: dict[str, Any], root_id: str) -> list[str]:
        """Generate initial reasoning thoughts from problem."""
        thought_ids = []

        # Decompose problem into sub-problems
        sub_problems = self._decompose_problem(problem)

        for i, sub_prob in enumerate(sub_problems[:5]):  # Limit initial thoughts
            node = GoTNode(
                content=f"Sub-problem {i+1}: {sub_prob}",
                thought_type="reasoning",
                confidence=0.8,
                metadata={"role": "sub_problem", "index": i, "parent": root_id},
            )
            node_id = self.graph.add_node(node)
            self.graph.add_edge(root_id, node_id, "decomposes_to")
            thought_ids.append(node_id)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"problem": problem, "sub_problem": sub_prob},
                output_data={"node_id": node_id, "content": node.content},
                confidence=0.8,
                metadata={"got_phase": "initial_thought", "sub_problem_index": i},
            )

        return thought_ids

    def _decompose_problem(self, problem: str) -> list[str]:
        """Decompose problem into sub-problems."""
        if self.llm_client:
            return self._decompose_llm(problem)
        return self._decompose_heuristic(problem)

    def _decompose_llm(self, problem: str) -> list[str]:
        return self._decompose_heuristic(problem)

    def _decompose_heuristic(self, problem: str) -> list[str]:
        """Heuristic problem decomposition."""
        # Simple keyword-based decomposition
        sub_problems = []

        problem_lower = problem.lower()
        if "calculate" in problem_lower or "compute" in problem_lower:
            sub_problems.extend([
                "Identify the mathematical formula needed",
                "Extract given values and variables",
                "Perform the calculation step by step",
                "Verify the result",
            ])
        elif "code" in problem_lower or "implement" in problem_lower:
            sub_problems.extend([
                "Define the function signature and parameters",
                "Design the algorithm/logic",
                "Handle edge cases",
                "Write the implementation",
                "Test with examples",
            ])
        elif "analyze" in problem_lower or "compare" in problem_lower:
            sub_problems.extend([
                "Identify the key criteria for comparison",
                "Gather information for each option",
                "Evaluate against criteria",
                "Synthesize findings",
            ])
        else:
            sub_problems.extend([
                "Understand the core question",
                "Identify key constraints and requirements",
                "Develop reasoning approach",
                "Derive the answer",
            ])

        return sub_problems

    def _expand_graph(self, problem: str, context: dict[str, Any]) -> None:
        """Iteratively expand the graph with new thoughts."""
        iteration = 0
        max_iterations = self.max_depth

        while iteration < max_iterations and len(self.graph.nodes) < self.max_nodes:
            iteration += 1

            # Get current leaves (nodes to expand)
            leaves = self.graph.get_leaves()
            if not leaves:
                break

            new_nodes_this_iter = 0

            for leaf in leaves:
                # Don't expand scoring/aggregation nodes
                if leaf.thought_type in ("scoring", "aggregation"):
                    continue

                # Generate next thoughts
                next_thoughts = self._generate_next_thoughts(leaf, problem, context)

                for thought_content, thought_type, metadata in next_thoughts:
                    if len(self.graph.nodes) >= self.max_nodes:
                        break

                    node = GoTNode(
                        content=thought_content,
                        thought_type=thought_type,
                        confidence=metadata.get("confidence", 0.7),
                        metadata={**metadata, "parent": leaf.node_id, "iteration": iteration},
                    )
                    node_id = self.graph.add_node(node)
                    self.graph.add_edge(leaf.node_id, node_id, "leads_to")

                    self.add_step(
                        step_type=StepType.THOUGHT,
                        input_data={"parent": leaf.content[:100], "thought_type": thought_type},
                        output_data={"node_id": node_id, "content": thought_content[:200]},
                        confidence=node.confidence,
                        metadata={"got_phase": "expand", "iteration": iteration},
                    )
                    new_nodes_this_iter += 1

            if new_nodes_this_iter == 0:
                break

            # Periodically add aggregation nodes
            if iteration % 3 == 0:
                self._add_aggregation_nodes(problem)

    def _generate_next_thoughts(
        self,
        node: GoTNode,
        problem: str,
        context: dict[str, Any],
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Generate next thoughts from a node."""
        thoughts = []

        if self.llm_client:
            return self._generate_thoughts_llm(node, problem)

        # Heuristic thought generation based on thought type
        if node.thought_type == "reasoning":
            # Generate reasoning continuations
            strategies = [
                ("deductive", f"Therefore, from '{node.content}', we can deduce "),
                ("elaborative", f"Elaborating on '{node.content}': "),
                ("alternative", f"An alternative perspective on '{node.content}': "),
                ("verification", f"Verifying '{node.content}': "),
            ]

            for strategy, prefix in strategies[:3]:
                thoughts.append((
                    f"{prefix}[{strategy} reasoning continuation]",
                    "reasoning",
                    {"strategy": strategy, "confidence": 0.7},
                ))

        return thoughts

    def _add_aggregation_nodes(self, problem: str) -> None:
        """Add aggregation nodes to synthesize related thoughts."""
        # Group nodes by metadata (e.g., same sub-problem)
        groups = defaultdict(list)
        for node in self.graph.nodes.values():
            if node.thought_type == "reasoning" and "sub_problem" in node.metadata.get("role", ""):
                idx = node.metadata.get("index", 0)
                groups[idx].append(node)

        for idx, nodes in groups.items():
            if len(nodes) > 1:
                # Create aggregation node
                synthesis = f"Synthesis of sub-problem {idx}: " + " | ".join(n.content[:50] for n in nodes)
                agg_node = GoTNode(
                    content=synthesis,
                    thought_type="aggregation",
                    confidence=min(n.confidence for n in nodes) * 0.9,
                    metadata={"role": "aggregation", "sources": [n.node_id for n in nodes]},
                )
                agg_id = self.graph.add_node(agg_node)

                for n in nodes:
                    self.graph.add_edge(n.node_id, agg_id, "aggregates_to")

    def _score_and_select(self, problem: str) -> GoTNode | None:
        """Score leaf nodes and select best solution path."""
        leaves = self.graph.get_leaves()
        if not leaves:
            return None

        # Score each leaf
        for leaf in leaves:
            leaf.metadata["solution_score"] = self._score_solution(leaf, problem)

        # Return highest scoring leaf
        best = max(leaves, key=lambda n: n.metadata.get("solution_score", 0))
        return best if best.metadata.get("solution_score", 0) > 0.5 else None

    def _score_solution(self, node: GoTNode, problem: str) -> float:
        """Score a potential solution node."""
        score = node.confidence * 0.5

        # Bonus for being an aggregation (synthesized)
        if node.thought_type == "aggregation":
            score += 0.2

        # Bonus for containing solution indicators
        solution_keywords = ["answer", "solution", "result", "conclusion", "therefore", "thus"]
        for kw in solution_keywords:
            if kw in node.content.lower():
                score += 0.05

        # Bonus for depth (more reasoning)
        path_len = len(self._get_path_to_root(node.node_id))
        score += min(path_len * 0.05, 0.3)

        return min(score, 1.0)

    def _get_path_to_root(self, node_id: str) -> list[str]:
        """Get path from node to root."""
        path = []
        current = node_id
        while current:
            path.append(current)
            preds = self.graph.reverse_adjacency.get(current, [])
            current = next(iter(preds)) if preds else None
        return path

    def _extract_answer(self, node: GoTNode, problem: str) -> str:
        """Extract final answer from solution node."""
        # Build answer from path
        path = self._get_path_to_root(node.node_id)
        path_nodes = [self.graph.nodes[nid] for nid in reversed(path)]

        answer_parts = [f"Solution path for: {problem}\n"]
        for i, n in enumerate(path_nodes):
            if n.thought_type != "reasoning" or "root" not in n.metadata.get("role", ""):
                answer_parts.append(f"  {i}. [{n.thought_type}] {n.content[:150]}")

        answer_parts.append(f"\nFinal synthesis: {node.content}")
        return "\n".join(answer_parts)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return graph-based solution."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "graph_of_thoughts",
                "total_nodes": len(self.graph.nodes),
                "total_edges": len(self.graph.edges),
                "thought_types": list(set(n.thought_type for n in self.graph.nodes.values())),
                "roots": len(self.graph.get_roots()),
                "leaves": len(self.graph.get_leaves()),
            },
            tool_calls=[{"tool": "got_reasoning", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on GoT graph quality."""
        node_count = len(self.graph.nodes)
        edge_count = len(self.graph.edges)
        thought_types = set(n.thought_type for n in self.graph.nodes.values())

        if trace.status == TraceStatus.COMPLETED:
            critique = (
                f"GoT constructed graph with {node_count} nodes, {edge_count} edges, "
                f"thought types: {thought_types}. Solution found with synthesis."
            )
            confidence = 0.8
            fixes = []
        else:
            critique = (
                f"GoT graph incomplete: {node_count} nodes, {edge_count} edges. "
                f"No satisfactory solution leaf found."
            )
            confidence = 0.4
            fixes = [
                "Increase max_nodes or max_depth",
                "Improve thought generation diversity",
                "Add more aggregation steps",
                "Refine scoring function",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)
"""
Tree-of-Thoughts Engine - P3-T6

BFS/DFS with backtracking, state evaluation, and pruning.
Implements Tree-of-Thoughts for deliberate problem solving.

Based on Yao et al. (2023) "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
"""

from __future__ import annotations

import heapq
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)

StateT = TypeVar("StateT")


class SearchStrategy(str, Enum):
    """Tree search strategies."""

    BFS = "bfs"
    DFS = "dfs"
    BEST_FIRST = "best_first"
    BEAM = "beam"


@dataclass(slots=True)
class ToTNode(Generic[StateT]):
    """A node in the Tree-of-Thoughts."""

    state: StateT
    parent: "ToTNode[StateT] | None" = None
    children: list["ToTNode[StateT]"] = field(default_factory=list)
    depth: int = 0
    score: float = 0.0
    visits: int = 0
    action: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_child(self, child: "ToTNode[StateT]") -> None:
        child.parent = self
        child.depth = self.depth + 1
        self.children.append(child)

    def get_path(self) -> list["ToTNode[StateT]"]:
        """Get path from root to this node."""
        path = []
        node = self
        while node:
            path.append(node)
            node = node.parent
        return list(reversed(path))

    def is_terminal(self) -> bool:
        """Check if node is terminal (no children or marked terminal)."""
        return self.metadata.get("terminal", False)


class StateEvaluator(ABC, Generic[StateT]):
    """Abstract state evaluator for ToT."""

    @abstractmethod
    def evaluate(self, state: StateT, problem: str) -> float:
        """Evaluate a state, return score 0.0-1.0."""
        pass

    @abstractmethod
    def is_solution(self, state: StateT, problem: str) -> bool:
        """Check if state represents a complete solution."""
        pass


class ThoughtGenerator(ABC, Generic[StateT]):
    """Abstract thought generator for ToT."""

    @abstractmethod
    def generate(self, state: StateT, problem: str) -> list[tuple[str, StateT]]:
        """Generate next thoughts from current state. Returns (action, new_state) pairs."""
        pass


class DefaultStateEvaluator(StateEvaluator[str]):
    """Default string-based state evaluator."""

    def __init__(self, llm_client: Any = None):
        self.llm_client = llm_client

    def evaluate(self, state: str, problem: str) -> float:
        """Evaluate state quality."""
        if self.llm_client:
            return self._evaluate_llm(state, problem)
        return self._evaluate_heuristic(state, problem)

    def _evaluate_llm(self, state: str, problem: str) -> float:
        """Evaluate using LLM."""
        # Would call LLM to evaluate
        return self._evaluate_heuristic(state, problem)

    def _evaluate_heuristic(self, state: str, problem: str) -> float:
        """Heuristic evaluation based on keywords and length."""
        score = 0.5  # Base score

        # Positive indicators
        positive_keywords = ["therefore", "thus", "hence", "conclude", "solution", "answer", "result"]
        for kw in positive_keywords:
            if kw in state.lower():
                score += 0.05

        # Negative indicators
        negative_keywords = ["maybe", "perhaps", "not sure", "unclear", "confused", "wrong"]
        for kw in negative_keywords:
            if kw in state.lower():
                score -= 0.1

        # Length bonus (more reasoning = better, up to a point)
        length_bonus = min(len(state) / 500, 0.3)
        score += length_bonus

        return max(0.0, min(1.0, score))

    def is_solution(self, state: str, problem: str) -> bool:
        """Check if state contains a solution."""
        solution_indicators = [
            "answer is", "solution is", "result is", "therefore",
            "final answer", "conclusion:", "in conclusion"
        ]
        state_lower = state.lower()
        return any(indicator in state_lower for indicator in solution_indicators)


class DefaultThoughtGenerator(ThoughtGenerator[str]):
    """Default string-based thought generator."""

    def __init__(self, llm_client: Any = None, max_thoughts: int = 3):
        self.llm_client = llm_client
        self.max_thoughts = max_thoughts

    def generate(self, state: str, problem: str) -> list[tuple[str, str]]:
        """Generate next thoughts."""
        if self.llm_client:
            return self._generate_llm(state, problem)
        return self._generate_heuristic(state, problem)

    def _generate_llm(self, state: str, problem: str) -> list[tuple[str, str]]:
        """Generate using LLM."""
        return self._generate_heuristic(state, problem)

    def _generate_heuristic(self, state: str, problem: str) -> list[tuple[str, str]]:
        """Heuristic thought generation."""
        thoughts = []

        # Different reasoning strategies
        strategies = [
            ("deductive", f"From {state}, we can deduce that "),
            ("inductive", f"Based on the pattern in {state}, we can induce that "),
            ("analogical", f"By analogy to similar problems, {state} suggests "),
            ("decomposition", f"Breaking down {state}, we need to consider "),
            ("verification", f"Let's verify: {state} implies "),
        ]

        for i, (strategy, prefix) in enumerate(strategies[:self.max_thoughts]):
            new_state = f"{state}\n\n{prefix}[reasoning step {i+1} using {strategy} reasoning]"
            thoughts.append((strategy, new_state))

        return thoughts


class ToTEngine(ReasoningEngine, Generic[StateT]):
    """
    Tree-of-Thoughts reasoning engine.

    Features:
    - Multiple search strategies (BFS, DFS, Best-First, Beam)
    - Configurable state evaluation and thought generation
    - Backtracking support
    - Pruning of low-scoring branches
    - Solution verification
    """

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        search_strategy: SearchStrategy = SearchStrategy.BEST_FIRST,
        max_depth: int = 10,
        max_nodes: int = 100,
        beam_width: int = 3,
        pruning_threshold: float = 0.3,
        state_evaluator: StateEvaluator[StateT] | None = None,
        thought_generator: ThoughtGenerator[StateT] | None = None,
        initial_state: StateT | None = None,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.search_strategy = search_strategy
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.beam_width = beam_width
        self.pruning_threshold = pruning_threshold
        self.llm_client = llm_client

        # Default components
        self.state_evaluator = state_evaluator or DefaultStateEvaluator(llm_client)
        self.thought_generator = thought_generator or DefaultThoughtGenerator(llm_client)
        self.initial_state = initial_state

        # Search state
        self._root: ToTNode[StateT] | None = None
        self._nodes_expanded = 0
        self._solutions: list[ToTNode[StateT]] = []

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run Tree-of-Thoughts search."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Initialize root node
        initial = self.initial_state or problem
        self._root = ToTNode(state=initial, metadata={"problem": problem})
        self._nodes_expanded = 0
        self._solutions = []

        # Log initial state
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "initial_state": str(initial)},
            output_data={"action": "initialized_tree", "strategy": self.search_strategy.value},
            confidence=1.0,
            metadata={"tot_phase": "init"},
        )

        # Run search
        solution_node = self._search(problem)

        # Log search statistics
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "nodes_expanded": self._nodes_expanded,
                "solutions_found": len(self._solutions),
                "max_depth_reached": self._get_max_depth(),
            },
            confidence=0.9,
            metadata={"tot_phase": "search_complete"},
        )

        if solution_node:
            # Extract solution path
            path = solution_node.get_path()
            trace.final_answer = self._extract_solution(path)
            trace.status = TraceStatus.COMPLETED

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"solution_node": str(solution_node.state)},
                output_data={
                    "solution_path_length": len(path),
                    "solution_score": solution_node.score,
                },
                confidence=solution_node.score,
                metadata={"tot_phase": "solution_found"},
            )
        else:
            trace.final_answer = "No solution found within search limits"
            trace.status = TraceStatus.FAILED

            self.add_step(
                step_type=StepType.REFLECTION,
                input_data={"problem": problem},
                output_data={
                    "critique": "Search exhausted without finding solution",
                    "nodes_expanded": self._nodes_expanded,
                },
                confidence=0.3,
                metadata={"tot_phase": "no_solution"},
            )

        self._save_trace(trace)
        return trace

    def _search(self, problem: str) -> ToTNode[StateT] | None:
        """Execute tree search based on strategy."""
        if self.search_strategy == SearchStrategy.BFS:
            return self._bfs_search(problem)
        elif self.search_strategy == SearchStrategy.DFS:
            return self._dfs_search(problem)
        elif self.search_strategy == SearchStrategy.BEST_FIRST:
            return self._best_first_search(problem)
        elif self.search_strategy == SearchStrategy.BEAM:
            return self._beam_search(problem)
        return self._best_first_search(problem)

    def _bfs_search(self, problem: str) -> ToTNode[StateT] | None:
        """Breadth-first search."""
        queue = deque([self._root])

        while queue and self._nodes_expanded < self.max_nodes:
            node = queue.popleft()

            if node.depth >= self.max_depth:
                continue

            if self.state_evaluator.is_solution(node.state, problem):
                node.metadata["terminal"] = True
                self._solutions.append(node)
                return node

            self._expand_node(node, problem, queue.append)
            self._nodes_expanded += 1

        return self._solutions[0] if self._solutions else None

    def _dfs_search(self, problem: str) -> ToTNode[StateT] | None:
        """Depth-first search with backtracking."""
        stack = [self._root]

        while stack and self._nodes_expanded < self.max_nodes:
            node = stack.pop()

            if node.depth >= self.max_depth:
                continue

            if self.state_evaluator.is_solution(node.state, problem):
                node.metadata["terminal"] = True
                self._solutions.append(node)
                return node

            # Expand and push children (reverse for proper DFS order)
            children = self._expand_node(node, problem, lambda c: None)
            for child in reversed(children):
                stack.append(child)

            self._nodes_expanded += 1

        return self._solutions[0] if self._solutions else None

    def _best_first_search(self, problem: str) -> ToTNode[StateT] | None:
        """Best-first search using priority queue (highest score first)."""
        # Use negative score for max-heap
        pq: list[tuple[float, int, ToTNode[StateT]]] = []
        counter = 0
        heapq.heappush(pq, (-self._root.score, counter, self._root))

        while pq and self._nodes_expanded < self.max_nodes:
            _, _, node = heapq.heappop(pq)

            if node.depth >= self.max_depth:
                continue

            if self.state_evaluator.is_solution(node.state, problem):
                node.metadata["terminal"] = True
                self._solutions.append(node)
                return node

            children = self._expand_node(node, problem, lambda c: None)
            for child in children:
                counter += 1
                heapq.heappush(pq, (-child.score, counter, child))

            self._nodes_expanded += 1

        return self._solutions[0] if self._solutions else None

    def _beam_search(self, problem: str) -> ToTNode[StateT] | None:
        """Beam search keeping top-k nodes at each level."""
        current_beam = [self._root]

        for depth in range(self.max_depth):
            if not current_beam or self._nodes_expanded >= self.max_nodes:
                break

            all_children = []
            for node in current_beam:
                if self.state_evaluator.is_solution(node.state, problem):
                    node.metadata["terminal"] = True
                    self._solutions.append(node)
                    return node

                children = self._expand_node(node, problem, lambda c: None)
                all_children.extend(children)
                self._nodes_expanded += 1

            # Prune and select top beam_width
            all_children.sort(key=lambda n: n.score, reverse=True)
            current_beam = all_children[:self.beam_width]

        return self._solutions[0] if self._solutions else None

    def _expand_node(
        self,
        node: ToTNode[StateT],
        problem: str,
        add_to_frontier: callable,
    ) -> list[ToTNode[StateT]]:
        """Expand a node by generating thoughts."""
        thoughts = self.thought_generator.generate(node.state, problem)
        children = []

        for action, new_state in thoughts:
            # Evaluate new state
            score = self.state_evaluator.evaluate(new_state, problem)

            # Prune low-scoring states
            if score < self.pruning_threshold:
                continue

            child = ToTNode(
                state=new_state,
                parent=node,
                depth=node.depth + 1,
                score=score,
                action=action,
                metadata={"problem": problem},
            )
            node.add_child(child)
            add_to_frontier(child)
            children.append(child)

            # Log expansion
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"parent_state": str(node.state)[:200], "action": action},
                output_data={"child_state": str(new_state)[:200], "score": score},
                confidence=score,
                metadata={"tot_phase": "expand", "depth": child.depth},
            )

        return children

    def _extract_solution(self, path: list[ToTNode[StateT]]) -> str:
        """Extract solution from path."""
        if not path:
            return "No solution"

        # Use the final node's state
        final_state = path[-1].state
        return str(final_state)

    def _get_max_depth(self) -> int:
        """Get maximum depth reached in tree."""
        if not self._root:
            return 0

        max_d = 0
        stack = [self._root]
        while stack:
            node = stack.pop()
            max_d = max(max_d, node.depth)
            stack.extend(node.children)
        return max_d

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return solution from ToT search."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "tree_of_thoughts",
                "strategy": self.search_strategy.value,
                "nodes_expanded": self._nodes_expanded,
                "solutions_found": len(self._solutions),
                "max_depth": self._get_max_depth(),
            },
            tool_calls=[{"tool": "tot_search", "args": {"problem": trace.problem, "strategy": self.search_strategy.value}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on ToT search quality."""
        if trace.status == TraceStatus.COMPLETED:
            critique = (
                f"ToT {self.search_strategy.value} search found solution after "
                f"{self._nodes_expanded} node expansions, "
                f"{len(self._solutions)} solutions, max depth {self._get_max_depth()}"
            )
            confidence = 0.8
            fixes = []
        else:
            critique = (
                f"ToT search failed: expanded {self._nodes_expanded} nodes, "
                f"max depth {self._get_max_depth()}, no solution found"
            )
            confidence = 0.3
            fixes = [
                "Increase max_nodes or max_depth",
                "Lower pruning_threshold",
                "Try different search strategy",
                "Improve state evaluator",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)
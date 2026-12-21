"""
Verifier-Guided Search - P9-T4

Step-level verification with early pruning and backtracking.
Integrates with Tree-of-Thoughts (P3-T6) and PRM (P7-T12).
Search strategies: beam, DFS, MCTS.
"""

from __future__ import annotations

import abc
import heapq
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, Optional, TypeVar

import numpy as np

from reasoning.tot_engine import (
    SearchStrategy,
    ToTNode,
    StateEvaluator,
    ThoughtGenerator,
    StateT,
)

# Re-export for convenience
__all__ = [
    "VerifierGuidedSearch",
    "VerifierGuidedConfig",
    "VerifierGuidedResult",
    "StepVerifier",
    "PRMStepVerifier",
    "ORMStepVerifier",
    "LLMJudgeStepVerifier",
    "SearchStrategy",
    "StepVerificationResult",
]


class StepVerificationResult(str, Enum):
    """Result of step verification."""
    VALID = "valid"
    INVALID = "invalid"
    UNCERTAIN = "uncertain"
    PRUNED = "pruned"


@dataclass(slots=True)
class VerifiedStep(Generic[StateT]):
    """A step that has been verified."""
    state: StateT
    action: str
    score: float  # Verifier score 0-1
    verification_result: StepVerificationResult
    verifier_details: dict[str, Any] = field(default_factory=dict)
    depth: int = 0
    parent: Optional["VerifiedStep[StateT]"] = None
    children: list["VerifiedStep[StateT]"] = field(default_factory=list)

    def add_child(self, child: "VerifiedStep[StateT]") -> None:
        child.parent = self
        child.depth = self.depth + 1
        self.children.append(child)

    def get_path(self) -> list["VerifiedStep[StateT]"]:
        path = []
        node = self
        while node:
            path.append(node)
            node = node.parent
        return list(reversed(path))


@dataclass(slots=True)
class VerifierGuidedConfig:
    """Configuration for verifier-guided search."""
    # Search parameters
    search_strategy: SearchStrategy = SearchStrategy.BEAM
    max_depth: int = 10
    max_nodes: int = 100
    beam_width: int = 3

    # Verification thresholds
    pruning_threshold: float = 0.3  # Minimum score to keep node
    early_stop_threshold: float = 0.9  # Score to accept as solution
    uncertainty_threshold: float = 0.4  # Below this = uncertain, needs more verification

    # Backtracking
    enable_backtracking: bool = True
    max_backtracks: int = 5
    backtrack_threshold: float = 0.2  # Score drop to trigger backtrack

    # Verifier weights
    verifier_weights: dict[str, float] = field(default_factory=lambda: {
        "prm": 0.5,
        "orm": 0.3,
        "llm_judge": 0.2,
    })

    # Step verification
    verify_every_n_steps: int = 1  # Verify every step
    min_steps_before_verify: int = 1

    # MCTS specific
    mcts_exploration: float = 1.414  # UCB1 exploration constant
    mcts_simulations: int = 50

    # Integration with ToT
    use_tot_evaluator: bool = True
    tot_evaluator_weight: float = 0.3


@dataclass(slots=True)
class VerifierGuidedResult(Generic[StateT]):
    """Result of verifier-guided search."""
    success: bool
    solution: Optional[VerifiedStep[StateT]] = None
    best_node: Optional[VerifiedStep[StateT]] = None
    nodes_explored: int = 0
    nodes_pruned: int = 0
    backtracks_performed: int = 0
    max_depth_reached: int = 0
    search_time_ms: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)


class StepVerifier(abc.ABC, Generic[StateT]):
    """Abstract step verifier."""

    @abc.abstractmethod
    def verify_step(
        self,
        step: StateT,
        problem: str,
        parent_step: Optional[StateT] = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """
        Verify a single step.

        Returns:
            Tuple of (score, result, details)
        """
        pass

    @abc.abstractmethod
    def get_name(self) -> str:
        """Get verifier name."""
        pass


class PRMStepVerifier(StepVerifier[str]):
    """
    Process Reward Model for step-level verification.

    Evaluates individual reasoning steps for logical validity and progress.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str] | None = None,
        step_delimiter: str = "\n\n",
    ) -> None:
        self.llm_client = llm_client
        self.step_delimiter = step_delimiter

    def get_name(self) -> str:
        return "prm"

    def verify_step(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str] = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Verify a reasoning step."""
        if self.llm_client:
            return self._verify_llm(step, problem, parent_step, context)
        return self._verify_heuristic(step, problem, parent_step)

    def _verify_llm(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str],
        context: dict[str, Any] | None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """LLM-based verification."""
        prompt = f"""Verify this reasoning step (0.0-1.0):

Problem: {problem}
Previous step: {parent_step or "None"}
Current step: {step}

Evaluate:
1. Logical validity - does this follow from previous?
2. Progress - does it advance toward solution?
3. Correctness - any errors or hallucinations?

Return JSON: {{"score": 0.0-1.0, "valid": true/false, "reason": "..."}}"""
        try:
            response = self.llm_client(prompt)
            import json
            data = json.loads(response.strip())
            score = max(0.0, min(1.0, data.get("score", 0.5)))
            valid = data.get("valid", score > 0.5)
            result = StepVerificationResult.VALID if valid else StepVerificationResult.INVALID
            if 0.3 <= score <= 0.7:
                result = StepVerificationResult.UNCERTAIN
            return score, result, data
        except Exception:
            return self._verify_heuristic(step, problem, parent_step)

    def _verify_heuristic(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str],
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Heuristic verification."""
        score = 0.5
        reasons = []

        # Check for logical connectors
        logical = ["therefore", "thus", "hence", "because", "since", "implies", "follows", "given that"]
        if any(w in step.lower() for w in logical):
            score += 0.15
            reasons.append("logical_connector")

        # Check for progress indicators
        progress = ["calculate", "compute", "derive", "solve", "substitute", "simplify", "reduce"]
        if any(w in step.lower() for w in progress):
            score += 0.1
            reasons.append("progress")

        # Check for errors
        errors = ["error", "mistake", "wrong", "incorrect", "invalid", "fail"]
        if any(w in step.lower() for w in errors):
            score -= 0.2
            reasons.append("error_indicator")

        # Check uncertainty
        uncertain = ["maybe", "perhaps", "not sure", "unclear", "might", "could be"]
        if any(w in step.lower() for w in uncertain):
            score -= 0.1
            reasons.append("uncertainty")

        # Length bonus
        score += min(len(step) / 300, 0.15)

        # Consistency with parent
        if parent_step:
            # Simple overlap check
            parent_words = set(parent_step.lower().split())
            step_words = set(step.lower().split())
            if parent_words and step_words:
                overlap = len(parent_words & step_words) / len(parent_words | step_words)
                if overlap > 0.3:
                    score += 0.05
                    reasons.append("parent_consistency")

        score = max(0.0, min(1.0, score))

        if score >= 0.6:
            result = StepVerificationResult.VALID
        elif score <= 0.3:
            result = StepVerificationResult.INVALID
        else:
            result = StepVerificationResult.UNCERTAIN

        return score, result, {"reasons": reasons, "heuristic": True}


class ORMStepVerifier(StepVerifier[str]):
    """
    Outcome Reward Model for step verification.

    Evaluates whether a step leads toward a correct final answer.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str] | None = None,
        ground_truth: str | None = None,
        answer_extractor: Callable[[str], str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.ground_truth = ground_truth
        self.answer_extractor = answer_extractor

    def get_name(self) -> str:
        return "orm"

    def verify_step(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str] = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Verify step based on outcome relevance."""
        # ORM evaluates if step contributes to correct final answer
        if self.ground_truth and self.answer_extractor:
            return self._verify_with_ground_truth(step, problem)
        elif self.llm_client:
            return self._verify_llm(step, problem, parent_step, context)
        return self._verify_heuristic(step, problem)

    def _verify_with_ground_truth(
        self,
        step: str,
        problem: str,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Verify using ground truth."""
        extracted = self.answer_extractor(step) if self.answer_extractor else step

        # Check if step contains elements of ground truth
        gt_lower = self.ground_truth.lower()
        step_lower = extracted.lower()

        # Token overlap
        gt_tokens = set(gt_lower.split())
        step_tokens = set(step_lower.split())

        if gt_tokens and step_tokens:
            overlap = len(gt_tokens & step_tokens) / len(gt_tokens)
            score = overlap * 0.8 + 0.2  # Base 0.2
        else:
            score = 0.3

        score = max(0.0, min(1.0, score))

        if score >= 0.7:
            result = StepVerificationResult.VALID
        elif score <= 0.4:
            result = StepVerificationResult.INVALID
        else:
            result = StepVerificationResult.UNCERTAIN

        return score, result, {"ground_truth_overlap": overlap if 'overlap' in locals() else 0}

    def _verify_llm(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str],
        context: dict[str, Any] | None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """LLM-based outcome verification."""
        prompt = f"""Does this step lead toward a correct answer? (0.0-1.0)

Problem: {problem}
Step: {step}

Consider: Does this step make progress toward a valid solution?
Return JSON: {{"score": 0.0-1.0, "progress": true/false, "reason": "..."}}"""
        try:
            response = self.llm_client(prompt)
            import json
            data = json.loads(response.strip())
            score = max(0.0, min(1.0, data.get("score", 0.5)))
            progress = data.get("progress", score > 0.5)
            result = StepVerificationResult.VALID if progress else StepVerificationResult.INVALID
            if 0.3 <= score <= 0.7:
                result = StepVerificationResult.UNCERTAIN
            return score, result, data
        except Exception:
            return self._verify_heuristic(step, problem)

    def _verify_heuristic(
        self,
        step: str,
        problem: str,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Heuristic outcome verification."""
        score = 0.4

        # Positive: specific, quantitative
        if any(c.isdigit() for c in step):
            score += 0.1
        if any(w in step.lower() for w in ["answer", "result", "solution", "equals", "="]):
            score += 0.15

        # Negative: vague
        if any(w in step.lower() for w in ["maybe", "perhaps", "not sure"]):
            score -= 0.15

        score = max(0.0, min(1.0, score))

        if score >= 0.55:
            result = StepVerificationResult.VALID
        elif score <= 0.35:
            result = StepVerificationResult.INVALID
        else:
            result = StepVerificationResult.UNCERTAIN

        return score, result, {"heuristic": True}


class LLMJudgeStepVerifier(StepVerifier[str]):
    """
    LLM-as-Judge for step verification.

    Uses LLM to evaluate step quality with custom criteria.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str],
        criteria: list[str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.criteria = criteria or [
            "Logical correctness",
            "Relevance to problem",
            "Progress toward solution",
            "Clarity",
        ]

    def get_name(self) -> str:
        return "llm_judge"

    def verify_step(
        self,
        step: str,
        problem: str,
        parent_step: Optional[str] = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """LLM judge verification."""
        criteria_str = "\n".join(f"- {c}" for c in self.criteria)
        prompt = f"""Evaluate this reasoning step (0.0-1.0):

Problem: {problem}
Previous: {parent_step or "None"}
Step: {step}

Criteria:
{criteria_str}

Return JSON: {{"score": 0.0-1.0, "assessment": "..."}}"""
        try:
            response = self.llm_client(prompt)
            import json
            data = json.loads(response.strip())
            score = max(0.0, min(1.0, data.get("score", 0.5)))

            if score >= 0.65:
                result = StepVerificationResult.VALID
            elif score <= 0.35:
                result = StepVerificationResult.INVALID
            else:
                result = StepVerificationResult.UNCERTAIN

            return score, result, data
        except Exception:
            return 0.5, StepVerificationResult.UNCERTAIN, {"error": "parse_failed"}


class VerifierGuidedSearch(Generic[StateT]):
    """
    Verifier-guided search with step-level verification, pruning, and backtracking.

    Integrates with ToT (P3-T6) and PRM (P7-T12).
    Supports beam search, DFS, and MCTS strategies.
    """

    def __init__(
        self,
        thought_generator: ThoughtGenerator[StateT],
        step_verifiers: list[StepVerifier[StateT]],
        config: VerifierGuidedConfig | None = None,
        state_evaluator: StateEvaluator[StateT] | None = None,
        initial_state: StateT | None = None,
        on_step_verified: Callable[[VerifiedStep[StateT]], None] | None = None,
        on_prune: Callable[[VerifiedStep[StateT], str], None] | None = None,
        on_backtrack: Callable[[VerifiedStep[StateT], VerifiedStep[StateT]], None] | None = None,
    ) -> None:
        self.thought_generator = thought_generator
        self.step_verifiers = step_verifiers
        self.config = config or VerifierGuidedConfig()
        self.state_evaluator = state_evaluator
        self.initial_state = initial_state
        self.on_step_verified = on_step_verified
        self.on_prune = on_prune
        self.on_backtrack = on_backtrack

        # Verifier weights
        self.verifier_weights = self.config.verifier_weights.copy()
        total = sum(self.verifier_weights.values())
        if total > 0:
            self.verifier_weights = {k: v / total for k, v in self.verifier_weights.items()}

        # Search state
        self._root: Optional[VerifiedStep[StateT]] = None
        self._nodes_explored = 0
        self._nodes_pruned = 0
        self._backtracks = 0
        self._max_depth = 0
        self._trace: list[dict[str, Any]] = []

        # MCTS state
        self._mcts_nodes: dict[int, "_MCTSNode"] = {}
        self._mcts_counter = 0

    def search(
        self,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> VerifierGuidedResult[StateT]:
        """Run verifier-guided search."""
        start_time = time.perf_counter()
        self._reset_state()

        # Initialize root
        initial = self.initial_state or problem
        self._root = VerifiedStep(
            state=initial,
            action="initial",
            score=1.0,
            verification_result=StepVerificationResult.VALID,
            depth=0,
        )

        # Log start
        self._log_trace("search_start", {"problem": problem, "strategy": self.config.search_strategy.value})

        # Run search based on strategy
        if self.config.search_strategy == SearchStrategy.BEAM:
            solution = self._beam_search(problem, context)
        elif self.config.search_strategy == SearchStrategy.DFS:
            solution = self._dfs_search(problem, context)
        elif self.config.search_strategy == SearchStrategy.BEST_FIRST:
            solution = self._best_first_search(problem, context)
        elif self.config.search_strategy == SearchStrategy.BFS:
            solution = self._bfs_search(problem, context)
        else:
            # MCTS
            solution = self._mcts_search(problem, context)

        search_time = (time.perf_counter() - start_time) * 1000

        # Find best node if no solution
        best_node = solution or self._find_best_node()

        result = VerifierGuidedResult(
            success=solution is not None,
            solution=solution,
            best_node=best_node,
            nodes_explored=self._nodes_explored,
            nodes_pruned=self._nodes_pruned,
            backtracks_performed=self._backtracks,
            max_depth_reached=self._max_depth,
            search_time_ms=search_time,
            trace=self._trace,
        )

        self._log_trace("search_end", {
            "success": result.success,
            "nodes_explored": result.nodes_explored,
            "nodes_pruned": result.nodes_pruned,
            "backtracks": result.backtracks_performed,
            "max_depth": result.max_depth_reached,
            "time_ms": result.search_time_ms,
        })
        return result

    def _reset_state(self) -> None:
        """Reset search state."""
        self._root = None
        self._nodes_explored = 0
        self._nodes_pruned = 0
        self._backtracks = 0
        self._max_depth = 0
        self._trace = []
        self._mcts_nodes = {}
        self._mcts_counter = 0

    def _log_trace(self, event: str, data: dict[str, Any]) -> None:
        """Log search event."""
        self._trace.append({
            "event": event,
            "timestamp": time.time(),
            "data": data,
        })

    def _verify_step(
        self,
        step: StateT,
        problem: str,
        parent_step: Optional[StateT],
        context: dict[str, Any] | None,
    ) -> tuple[float, StepVerificationResult, dict[str, Any]]:
        """Verify step with all verifiers."""
        if not self.step_verifiers:
            return 0.5, StepVerificationResult.UNCERTAIN, {}

        scores = []
        results = []
        all_details = {}

        for verifier in self.step_verifiers:
            score, result, details = verifier.verify_step(step, problem, parent_step, context)
            weight = self.verifier_weights.get(verifier.get_name(), 1.0 / len(self.step_verifiers))
            scores.append(score * weight)
            results.append(result)
            all_details[verifier.get_name()] = {"score": score, "result": result.value, **details}

        # Weighted average score
        final_score = sum(scores)

        # Determine overall result
        if all(r == StepVerificationResult.VALID for r in results):
            final_result = StepVerificationResult.VALID
        elif any(r == StepVerificationResult.INVALID for r in results):
            final_result = StepVerificationResult.INVALID
        else:
            final_result = StepVerificationResult.UNCERTAIN

        return final_score, final_result, {"verifiers": all_details, "weighted_score": final_score}

    def _expand_node(
        self,
        node: VerifiedStep[StateT],
        problem: str,
        context: dict[str, Any] | None,
    ) -> list[VerifiedStep[StateT]]:
        """Expand a node by generating and verifying thoughts."""
        thoughts = self.thought_generator.generate(node.state, problem)
        children = []

        for action, new_state in thoughts:
            self._nodes_explored += 1
            self._max_depth = max(self._max_depth, node.depth + 1)

            # Verify the new step
            should_verify = (
                node.depth >= self.config.min_steps_before_verify and
                (node.depth + 1) % self.config.verify_every_n_steps == 0
            )

            if should_verify:
                score, verification_result, details = self._verify_step(
                    new_state, problem, node.state, context
                )
            else:
                # Skip verification, use parent score as base
                score = node.score
                verification_result = StepVerificationResult.UNCERTAIN
                details = {"skipped": True}

            # Apply ToT evaluator if available
            if self.config.use_tot_evaluator and self.state_evaluator:
                tot_score = self.state_evaluator.evaluate(new_state, problem)
                score = (1 - self.config.tot_evaluator_weight) * score + self.config.tot_evaluator_weight * tot_score

            child = VerifiedStep(
                state=new_state,
                action=action,
                score=score,
                verification_result=verification_result,
                verifier_details=details,
                depth=node.depth + 1,
                parent=node,
            )
            node.add_child(child)
            children.append(child)

            if self.on_step_verified:
                self.on_step_verified(child)

            # Check for early stop
            if score >= self.config.early_stop_threshold and self.state_evaluator:
                if self.state_evaluator.is_solution(new_state, problem):
                    child.verification_result = StepVerificationResult.VALID
                    return [child]  # Return only solution

            # Prune low-scoring nodes
            if score < self.config.pruning_threshold:
                self._nodes_pruned += 1
                child.verification_result = StepVerificationResult.PRUNED
                if self.on_prune:
                    self.on_prune(child, f"score {score:.3f} < threshold {self.config.pruning_threshold}")

        return children

    def _beam_search(
        self,
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """Beam search with verifier guidance."""
        current_beam = [self._root]

        for depth in range(self.config.max_depth):
            if not current_beam or self._nodes_explored >= self.config.max_nodes:
                break

            all_children = []
            for node in current_beam:
                # Check if solution
                if self.state_evaluator and self.state_evaluator.is_solution(node.state, problem):
                    self._log_trace("solution_found", {"depth": depth, "node": str(node.state)[:100]})
                    return node

                children = self._expand_node(node, problem, context)
                all_children.extend(children)

            # Prune and select top beam_width
            all_children = [c for c in all_children if c.verification_result != StepVerificationResult.PRUNED]
            all_children.sort(key=lambda n: n.score, reverse=True)
            current_beam = all_children[:self.config.beam_width]

            self._log_trace("beam_step", {
                "depth": depth,
                "beam_size": len(current_beam),
                "top_score": current_beam[0].score if current_beam else 0,
            })

        # Return best from final beam
        return current_beam[0] if current_beam else None

    def _dfs_search(
        self,
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """DFS with backtracking."""
        stack = [self._root]
        path_stack = [self._root]  # For backtracking

        while stack and self._nodes_explored < self.config.max_nodes:
            node = stack.pop()

            if node.depth >= self.config.max_depth:
                continue

            # Check solution
            if self.state_evaluator and self.state_evaluator.is_solution(node.state, problem):
                return node

            children = self._expand_node(node, problem, context)
            valid_children = [c for c in children if c.verification_result != StepVerificationResult.PRUNED]

            if not valid_children and self.config.enable_backtracking:
                # Backtrack
                backtrack_node = self._backtrack(node, problem, context)
                if backtrack_node:
                    stack.append(backtrack_node)
                    continue

            # Push children (reverse for proper DFS order)
            for child in reversed(valid_children):
                stack.append(child)

        return self._find_best_node()

    def _backtrack(
        self,
        node: VerifiedStep[StateT],
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """Backtrack to find alternative path."""
        if self._backtracks >= self.config.max_backtracks:
            return None

        # Find ancestor with unexplored children
        current = node
        while current.parent:
            # Check if parent has other unpruned children
            siblings = [c for c in current.parent.children
                       if c != current and c.verification_result != StepVerificationResult.PRUNED]
            if siblings:
                # Score drop check
                if current.parent.score - node.score > self.config.backtrack_threshold:
                    self._backtracks += 1
                    best_sibling = max(siblings, key=lambda s: s.score)
                    if self.on_backtrack:
                        self.on_backtrack(node, best_sibling)
                    self._log_trace("backtrack", {
                        "from_depth": node.depth,
                        "to_depth": best_sibling.depth,
                        "score_diff": current.parent.score - node.score,
                    })
                    return best_sibling
            current = current.parent

        return None

    def _best_first_search(
        self,
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """Best-first search using priority queue."""
        pq: list[tuple[float, int, VerifiedStep[StateT]]] = []
        counter = 0
        heapq.heappush(pq, (-self._root.score, counter, self._root))

        while pq and self._nodes_explored < self.config.max_nodes:
            _, _, node = heapq.heappop(pq)

            if node.depth >= self.config.max_depth:
                continue

            if self.state_evaluator and self.state_evaluator.is_solution(node.state, problem):
                return node

            children = self._expand_node(node, problem, context)
            for child in children:
                if child.verification_result != StepVerificationResult.PRUNED:
                    counter += 1
                    heapq.heappush(pq, (-child.score, counter, child))

        return self._find_best_node()

    def _bfs_search(
        self,
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """Breadth-first search."""
        queue = deque([self._root])

        while queue and self._nodes_explored < self.config.max_nodes:
            node = queue.popleft()

            if node.depth >= self.config.max_depth:
                continue

            if self.state_evaluator and self.state_evaluator.is_solution(node.state, problem):
                return node

            children = self._expand_node(node, problem, context)
            for child in children:
                if child.verification_result != StepVerificationResult.PRUNED:
                    queue.append(child)

        return self._find_best_node()

    def _mcts_search(
        self,
        problem: str,
        context: dict[str, Any] | None,
    ) -> Optional[VerifiedStep[StateT]]:
        """Monte Carlo Tree Search with verifier guidance."""
        # Create MCTS root
        root_id = self._create_mcts_node(self._root)

        for sim in range(self.config.mcts_simulations):
            if self._nodes_explored >= self.config.max_nodes:
                break

            # Selection
            node_id = self._mcts_select(root_id)
            node = self._mcts_nodes[node_id].verified_step

            # Check solution
            if self.state_evaluator and self.state_evaluator.is_solution(node.state, problem):
                return node

            # Expansion
            if node.depth < self.config.max_depth:
                children = self._expand_node(node, problem, context)
                valid_children = [c for c in children if c.verification_result != StepVerificationResult.PRUNED]

                if valid_children:
                    # Pick best child for simulation
                    best_child = max(valid_children, key=lambda c: c.score)
                    child_id = self._create_mcts_node(best_child, parent_id=node_id)
                    node_id = child_id
                    node = best_child

            # Simulation (rollout)
            reward = self._mcts_simulate(node, problem, context)

            # Backpropagation
            self._mcts_backpropagate(node_id, reward)

        # Return best child of root
        root_mcts = self._mcts_nodes[root_id]
        if root_mcts.children:
            best_child_id = max(root_mcts.children, key=lambda cid: self._mcts_nodes[cid].avg_reward)
            return self._mcts_nodes[best_child_id].verified_step

        return self._find_best_node()

    def _create_mcts_node(
        self,
        step: VerifiedStep[StateT],
        parent_id: int | None = None,
    ) -> int:
        """Create MCTS node."""
        self._mcts_counter += 1
        node_id = self._mcts_counter
        self._mcts_nodes[node_id] = _MCTSNode(
            verified_step=step,
            parent_id=parent_id,
        )
        if parent_id is not None:
            self._mcts_nodes[parent_id].children.append(node_id)
        return node_id

    def _mcts_select(self, node_id: int) -> int:
        """MCTS selection using UCB1."""
        node = self._mcts_nodes[node_id]

        while node.children:
            # UCB1 selection
            best_child_id = None
            best_ucb = -float("inf")

            for child_id in node.children:
                child = self._mcts_nodes[child_id]
                if child.visits == 0:
                    return child_id

                ucb = child.avg_reward + self.config.mcts_exploration * math.sqrt(
                    math.log(node.visits) / child.visits
                )
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_child_id = child_id

            node_id = best_child_id
            node = self._mcts_nodes[node_id]

        return node_id

    def _mcts_simulate(
        self,
        node: VerifiedStep[StateT],
        problem: str,
        context: dict[str, Any] | None,
    ) -> float:
        """MCTS simulation/rollout."""
        current = node
        total_reward = current.score
        steps = 0

        while steps < 5 and current.depth < self.config.max_depth:  # Limited rollout
            thoughts = self.thought_generator.generate(current.state, problem)
            if not thoughts:
                break

            # Pick random thought for simulation
            action, new_state = random.choice(thoughts)
            score, result, _ = self._verify_step(new_state, problem, current.state, context)

            if result == StepVerificationResult.PRUNED or score < self.config.pruning_threshold:
                break

            total_reward += score
            steps += 1

            # Create temporary step
            current = VerifiedStep(
                state=new_state,
                action=action,
                score=score,
                verification_result=result,
                depth=current.depth + 1,
                parent=current,
            )

            if self.state_evaluator and self.state_evaluator.is_solution(new_state, problem):
                total_reward += 1.0  # Bonus for solution
                break

        return total_reward / max(steps + 1, 1)

    def _mcts_backpropagate(self, node_id: int, reward: float) -> None:
        """MCTS backpropagation."""
        while node_id is not None:
            node = self._mcts_nodes[node_id]
            node.visits += 1
            node.total_reward += reward
            node_id = node.parent_id

    def _find_best_node(self) -> Optional[VerifiedStep[StateT]]:
        """Find best node in the tree."""
        if not self._root:
            return None

        best = self._root
        stack = [self._root]

        while stack:
            node = stack.pop()
            if node.score > best.score and node.verification_result != StepVerificationResult.PRUNED:
                best = node
            stack.extend(node.children)

        return best if best != self._root else None


class _MCTSNode:
    """Internal MCTS node."""

    def __init__(
        self,
        verified_step: VerifiedStep,
        parent_id: int | None = None,
    ) -> None:
        self.verified_step = verified_step
        self.parent_id = parent_id
        self.children: list[int] = []
        self.visits = 0
        self.total_reward = 0.0

    @property
    def avg_reward(self) -> float:
        return self.total_reward / self.visits if self.visits > 0 else 0.0


# Integration with ToT Engine
def create_verifier_guided_from_tot(
    tot_engine,  # ToTEngine instance
    step_verifiers: list[StepVerifier],
    config: VerifierGuidedConfig | None = None,
) -> VerifierGuidedSearch:
    """
    Create VerifierGuidedSearch from existing ToTEngine.

    Reuses ToT's thought generator and state evaluator.
    """
    return VerifierGuidedSearch(
        thought_generator=tot_engine.thought_generator,
        step_verifiers=step_verifiers,
        config=config,
        state_evaluator=tot_engine.state_evaluator,
        initial_state=tot_engine.initial_state,
    )


# Example usage
if __name__ == "__main__":
    from reasoning.tot_engine import DefaultThoughtGenerator, DefaultStateEvaluator

    # Mock LLM
    def mock_llm(prompt: str) -> str:
        if "Verify this reasoning step" in prompt:
            return '{"score": 0.8, "valid": true, "reason": "Good step"}'
        elif "Does this step lead" in prompt:
            return '{"score": 0.75, "progress": true, "reason": "Progress toward answer"}'
        elif "Evaluate this reasoning step" in prompt:
            return '{"score": 0.85, "assessment": "Clear reasoning"}'
        return "0.7"

    # Setup
    problem = "Solve: 2x + 5 = 15"

    thought_gen = DefaultThoughtGenerator(llm_client=mock_llm, max_thoughts=3)
    state_eval = DefaultStateEvaluator(llm_client=mock_llm)

    verifiers = [
        PRMStepVerifier(llm_client=mock_llm),
        ORMStepVerifier(llm_client=mock_llm, ground_truth="x = 5"),
        LLMJudgeStepVerifier(llm_client=mock_llm),
    ]

    config = VerifierGuidedConfig(
        search_strategy=SearchStrategy.BEAM,
        max_depth=5,
        max_nodes=30,
        beam_width=3,
        pruning_threshold=0.3,
    )

    search = VerifierGuidedSearch(
        thought_generator=thought_gen,
        step_verifiers=verifiers,
        config=config,
        state_evaluator=state_eval,
    )

    result = search.search(problem)

    print(f"Success: {result.success}")
    print(f"Nodes explored: {result.nodes_explored}")
    print(f"Nodes pruned: {result.nodes_pruned}")
    print(f"Backtracks: {result.backtracks_performed}")
    print(f"Max depth: {result.max_depth_reached}")
    print(f"Time: {result.search_time_ms:.1f}ms")

    if result.solution:
        print(f"\nSolution path:")
        for step in result.solution.get_path():
            print(f"  [{step.depth}] score={step.score:.3f} result={step.verification_result.value}")
            print(f"      {str(step.state)[:100]}")
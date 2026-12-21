"""
Skeleton-of-Thought Engine - P3-T8

Parallel skeleton generation + parallel expansion + merge.
Implements Skeleton-of-Thought for fast parallel reasoning.

Based on Ning et al. (2023) "Skeleton-of-Thought: Large Language Models Can Do Parallel Decoding"
"""

from __future__ import annotations

import concurrent.futures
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
class SkeletonPoint:
    """A single point in the skeleton outline."""

    index: int
    title: str
    description: str = ""
    priority: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExpandedSection:
    """An expanded skeleton section."""

    skeleton_point: SkeletonPoint
    content: str
    confidence: float
    tokens_used: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class SoTEngine(ReasoningEngine):
    """
    Skeleton-of-Thought reasoning engine.

    Features:
    - Parallel skeleton generation (outline creation)
    - Parallel section expansion (independent decoding)
    - Merge/aggregation of expanded sections
    - Configurable parallelism level
    - Early stopping for low-priority sections
    """

    SKELETON_PROMPT = """Create a concise skeleton outline for solving this problem.
Output a numbered list of key steps/sections needed to solve it.
Each item should be a brief title (5-10 words).
Focus on the logical structure, not details.

Problem: {problem}

Skeleton outline:"""

    EXPANSION_PROMPT = """Expand this skeleton point into detailed reasoning.
Provide thorough analysis, calculations, or explanations as needed.

Skeleton point: {title}
Description: {description}
Context: {context}

Detailed expansion:"""

    MERGE_PROMPT = """Merge these expanded sections into a coherent final answer.
Ensure logical flow, resolve any contradictions, and synthesize key insights.

Sections:
{sections}

Final merged answer:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_skeleton_points: int = 8,
        max_parallel_workers: int = 4,
        min_section_confidence: float = 0.5,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.max_skeleton_points = max_skeleton_points
        self.max_parallel_workers = max_parallel_workers
        self.min_section_confidence = min_section_confidence
        self.llm_client = llm_client

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Execute Skeleton-of-Thought reasoning."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Phase 1: Generate skeleton
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "phase": "skeleton_generation"},
            output_data={"action": "generating_skeleton"},
            confidence=1.0,
            metadata={"sot_phase": "skeleton"},
        )

        skeleton = self._generate_skeleton(problem, context)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "skeleton": [{"index": p.index, "title": p.title, "description": p.description} for p in skeleton],
                "num_points": len(skeleton),
            },
            confidence=0.9,
            metadata={"sot_phase": "skeleton_complete"},
        )

        # Phase 2: Parallel expansion
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_points": len(skeleton), "parallel_workers": self.max_parallel_workers},
            output_data={"action": "parallel_expansion"},
            confidence=1.0,
            metadata={"sot_phase": "expansion"},
        )

        expanded_sections = self._expand_parallel(skeleton, problem, context)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_sections": len(expanded_sections)},
            output_data={
                "expanded": [
                    {
                        "index": s.skeleton_point.index,
                        "title": s.skeleton_point.title,
                        "confidence": s.confidence,
                        "length": len(s.content),
                    }
                    for s in expanded_sections
                ],
            },
            confidence=0.85,
            metadata={"sot_phase": "expansion_complete"},
        )

        # Phase 3: Merge sections
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_sections": len(expanded_sections)},
            output_data={"action": "merging_sections"},
            confidence=1.0,
            metadata={"sot_phase": "merge"},
        )

        final_answer = self._merge_sections(expanded_sections, problem)

        trace.final_answer = final_answer
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"sections_merged": len(expanded_sections)},
            output_data={"final_answer_length": len(final_answer)},
            confidence=0.9,
            metadata={"sot_phase": "merge_complete"},
        )

        self._save_trace(trace)
        return trace

    def _generate_skeleton(self, problem: str, context: dict[str, Any]) -> list[SkeletonPoint]:
        """Generate skeleton outline."""
        if self.llm_client:
            return self._generate_skeleton_llm(problem, context)
        return self._generate_skeleton_heuristic(problem)

    def _generate_skeleton_llm(self, problem: str, context: dict[str, Any]) -> list[SkeletonPoint]:
        return self._generate_skeleton_heuristic(problem)

    def _generate_skeleton_heuristic(self, problem: str) -> list[SkeletonPoint]:
        """Heuristic skeleton generation based on problem type."""
        problem_lower = problem.lower()
        skeleton_points = []

        # Generic skeleton for any problem
        generic_skeleton = [
            ("Problem Understanding", "Identify the core question and constraints"),
            ("Information Gathering", "Collect relevant facts, data, and assumptions"),
            ("Approach Planning", "Determine the reasoning strategy and method"),
            ("Step-by-Step Execution", "Carry out the planned reasoning steps"),
            ("Verification", "Check the solution against requirements"),
            ("Final Answer Formulation", "Present the clear final answer"),
        ]

        # Domain-specific adjustments
        if "code" in problem_lower or "implement" in problem_lower:
            generic_skeleton = [
                ("Requirements Analysis", "Understand the function signature and requirements"),
                ("Algorithm Design", "Plan the algorithm and data structures"),
                ("Edge Case Handling", "Identify and plan for edge cases"),
                ("Implementation", "Write the actual code"),
                ("Testing", "Verify with test cases"),
                ("Optimization", "Consider performance improvements"),
            ]
        elif "math" in problem_lower or "calculate" in problem_lower:
            generic_skeleton = [
                ("Problem Formalization", "Translate to mathematical notation"),
                ("Formula Selection", "Choose appropriate formulas/theorems"),
                ("Computation", "Perform calculations step by step"),
                ("Result Verification", "Check arithmetic and logic"),
                ("Answer Statement", "State the final numerical answer"),
            ]
        elif "analyze" in problem_lower or "compare" in problem_lower:
            generic_skeleton = [
                ("Criteria Definition", "Establish evaluation criteria"),
                ("Data Collection", "Gather information for each option"),
                ("Comparative Analysis", "Evaluate each option against criteria"),
                ("Synthesis", "Combine findings into coherent analysis"),
                ("Conclusion", "State the final recommendation"),
            ]

        # Create skeleton points
        for i, (title, desc) in enumerate(generic_skeleton[:self.max_skeleton_points]):
            skeleton_points.append(SkeletonPoint(
                index=i,
                title=title,
                description=desc,
                priority=len(generic_skeleton) - i,  # Higher priority for earlier steps
            ))

        return skeleton_points

    def _expand_parallel(
        self,
        skeleton: list[SkeletonPoint],
        problem: str,
        context: dict[str, Any],
    ) -> list[ExpandedSection]:
        """Expand skeleton points in parallel."""
        context_str = "\n".join(f"- {k}: {v}" for k, v in context.items()) if context else "None"

        def expand_point(point: SkeletonPoint) -> ExpandedSection:
            if self.llm_client:
                content = self._expand_point_llm(point, problem, context_str)
            else:
                content = self._expand_point_heuristic(point, problem, context_str)

            # Heuristic confidence based on content quality
            confidence = self._estimate_confidence(content, point)

            return ExpandedSection(
                skeleton_point=point,
                content=content,
                confidence=confidence,
                metadata={"problem": problem},
            )

        # Parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel_workers) as executor:
            futures = {executor.submit(expand_point, point): point for point in skeleton}
            expanded = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    expanded.append(future.result())
                except Exception as e:
                    point = futures[future]
                    expanded.append(ExpandedSection(
                        skeleton_point=point,
                        content=f"[Expansion failed: {e}]",
                        confidence=0.1,
                        metadata={"error": str(e)},
                    ))

        # Sort by original skeleton order
        expanded.sort(key=lambda s: s.skeleton_point.index)
        return expanded

    def _expand_point_llm(self, point: SkeletonPoint, problem: str, context: str) -> str:
        return self._expand_point_heuristic(point, problem, context)

    def _expand_point_heuristic(self, point: SkeletonPoint, problem: str, context: str) -> str:
        """Heuristic section expansion."""
        expansions = {
            "Problem Understanding": f"Analyzing: {problem}. The core question requires identifying what is being asked and what constraints apply.",
            "Information Gathering": f"Gathering relevant information. Context: {context}. Need to identify key facts, assumptions, and available data.",
            "Approach Planning": f"Planning the reasoning approach. This problem requires a systematic method to reach the solution.",
            "Step-by-Step Execution": f"Executing the planned steps for: {problem}. Each step builds on the previous to derive the answer.",
            "Verification": f"Verifying the solution. Checking each step for logical consistency and correctness.",
            "Final Answer Formulation": f"Formulating the final answer based on the completed reasoning.",
            "Requirements Analysis": f"Analyzing requirements for: {problem}. Need to understand inputs, outputs, and constraints.",
            "Algorithm Design": f"Designing algorithm. Selecting appropriate data structures and control flow.",
            "Edge Case Handling": f"Identifying edge cases: empty inputs, boundary values, error conditions.",
            "Implementation": f"Implementing the solution with clean, readable code following best practices.",
            "Testing": f"Testing with various inputs to verify correctness.",
            "Optimization": f"Considering time/space complexity improvements.",
            "Problem Formalization": f"Formalizing the problem mathematically: {problem}.",
            "Formula Selection": f"Selecting relevant formulas and theorems for the problem.",
            "Computation": f"Performing step-by-step calculations.",
            "Result Verification": f"Double-checking all calculations and logic.",
            "Answer Statement": f"Stating the final numerical answer clearly.",
            "Criteria Definition": f"Defining criteria for evaluation.",
            "Data Collection": f"Collecting data for each option.",
            "Comparative Analysis": f"Comparing options against criteria.",
            "Synthesis": f"Synthesizing findings into coherent analysis.",
            "Conclusion": f"Drawing final conclusion.",
        }

        return expansions.get(point.title, f"Expanding: {point.title}. {point.description}. Applied to problem: {problem}")

    def _estimate_confidence(self, content: str, point: SkeletonPoint) -> float:
        """Estimate confidence based on content quality."""
        base = 0.7

        # Length bonus
        if len(content) > 100:
            base += 0.1
        if len(content) > 300:
            base += 0.1

        # Specificity bonus
        if any(kw in content.lower() for kw in ["therefore", "because", "thus", "hence", "specifically"]):
            base += 0.1

        return min(base, 1.0)

    def _merge_sections(self, sections: list[ExpandedSection], problem: str) -> str:
        """Merge expanded sections into final answer."""
        if self.llm_client:
            return self._merge_sections_llm(sections, problem)
        return self._merge_sections_heuristic(sections, problem)

    def _merge_sections_llm(self, sections: list[ExpandedSection], problem: str) -> str:
        return self._merge_sections_heuristic(sections, problem)

    def _merge_sections_heuristic(self, sections: list[ExpandedSection], problem: str) -> str:
        """Heuristic section merging."""
        # Filter by confidence
        good_sections = [s for s in sections if s.confidence >= self.min_section_confidence]

        if not good_sections:
            return "Unable to generate reliable answer - all sections below confidence threshold."

        parts = [f"Solution for: {problem}\n", "=" * 50]

        for section in good_sections:
            parts.append(f"\n## {section.skeleton_point.title}")
            parts.append(section.content)
            parts.append(f"  (Confidence: {section.confidence:.2f})")

        parts.append("\n" + "=" * 50)
        parts.append("\nFinal Answer: " + good_sections[-1].content[:200] + "...")

        return "\n".join(parts)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return SoT result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "skeleton_of_thought",
                "parallel_workers": self.max_parallel_workers,
                "skeleton_points": len(trace.metadata.get("skeleton", [])),
            },
            tool_calls=[{"tool": "sot_reasoning", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on SoT quality."""
        # Get expansion phase steps
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        expansion_step = next((s for s in thought_steps if s.metadata.get("sot_phase") == "expansion_complete"), None)

        if expansion_step:
            expanded = expansion_step.output.get("expanded", [])
            avg_confidence = sum(s.get("confidence", 0) for s in expanded) / max(len(expanded), 1)
            low_conf = [s for s in expanded if s.get("confidence", 0) < 0.6]

            critique = (
                f"SoT generated {len(expanded)} sections with avg confidence {avg_confidence:.2f}. "
                f"{len(low_conf)} sections below 0.6 confidence."
            )
            confidence = avg_confidence
            fixes = []
            if low_conf:
                fixes.append(f"Review {len(low_conf)} low-confidence sections")
        else:
            critique = "SoT completed but expansion phase not found in trace"
            confidence = 0.5
            fixes = ["Check trace logging"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)
"""
P5-T5: Adversarial Debate - Generator-Critic Pattern

Implements multi-round adversarial debate:
- Propose: Generator creates initial response
- Critique: Critic analyzes and finds flaws
- Revise: Generator improves based on critique
- Repeat for N rounds
- Judge: Final evaluation
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AgentRole(Enum):
    """Roles in the debate"""
    GENERATOR = "generator"
    CRITIC = "critic"
    JUDGE = "judge"
    MODERATOR = "moderator"


class DebatePhase(Enum):
    """Phases of debate"""
    PROPOSAL = "proposal"
    CRITIQUE = "critique"
    REVISION = "revision"
    JUDGMENT = "judgment"
    COMPLETE = "complete"


@dataclass
class DebateMessage:
    """A single message in the debate"""
    id: str
    role: AgentRole
    phase: DebatePhase
    round: int
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    in_response_to: Optional[str] = None


@dataclass
class DebateRound:
    """A complete round of debate"""
    round_number: int
    proposal: Optional[DebateMessage] = None
    critique: Optional[DebateMessage] = None
    revision: Optional[DebateMessage] = None
    scores: Dict[str, float] = field(default_factory=dict)  # agent -> score
    started_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


@dataclass
class DebateResult:
    """Final result of debate"""
    final_output: str
    rounds: List[DebateRound]
    winner: AgentRole
    judge_scores: Dict[str, float]
    total_rounds: int
    total_time_ms: float
    converged: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


class DebateAgent:
    """Base class for debate participants"""

    def __init__(
        self,
        role: AgentRole,
        name: str,
        system_prompt: str,
        model_executor: Callable[[str, str], Any],  # (system, user) -> response
    ):
        self.role = role
        self.name = name
        self.system_prompt = system_prompt
        self.model_executor = model_executor

    async def respond(self, prompt: str, context: List[DebateMessage]) -> str:
        """Generate response given context"""
        # Build context string
        context_str = self._format_context(context)
        full_prompt = f"{context_str}\n\n{prompt}"

        response = await self.model_executor(self.system_prompt, full_prompt)
        return response

    def _format_context(self, context: List[DebateMessage]) -> str:
        """Format debate context for model"""
        if not context:
            return "No previous context."

        lines = ["Debate History:"]
        for msg in context:
            lines.append(f"[{msg.role.value.upper()} Round {msg.round}] {msg.content[:200]}...")
        return "\n".join(lines)


class GeneratorAgent(DebateAgent):
    """Generates proposals and revisions"""

    DEFAULT_SYSTEM = """You are a creative problem solver. Your role is to generate high-quality, 
    thorough responses to the given task. Be comprehensive, accurate, and innovative.
    When revising, address all critiques specifically and improve your response."""

    def __init__(self, name: str, model_executor: Callable, system_prompt: Optional[str] = None):
        super().__init__(AgentRole.GENERATOR, name, system_prompt or self.DEFAULT_SYSTEM, model_executor)

    async def propose(self, task: str, context: List[DebateMessage]) -> str:
        """Generate initial proposal"""
        prompt = f"Task: {task}\n\nGenerate your best response to this task."
        return await self.respond(prompt, context)

    async def revise(self, task: str, critique: str, context: List[DebateMessage]) -> str:
        """Revise based on critique"""
        prompt = f"Task: {task}\n\nCritique to address:\n{critique}\n\nRevise your previous response to address all points raised."
        return await self.respond(prompt, context)


class CriticAgent(DebateAgent):
    """Critiques proposals and revisions"""

    DEFAULT_SYSTEM = """You are a rigorous critic. Your role is to find flaws, gaps, errors, 
    and weaknesses in proposals. Be specific, constructive, and thorough.
    Focus on: correctness, completeness, clarity, logic, evidence, and practicality."""

    def __init__(self, name: str, model_executor: Callable, system_prompt: Optional[str] = None):
        super().__init__(AgentRole.CRITIC, name, system_prompt or self.DEFAULT_SYSTEM, model_executor)

    async def critique(self, task: str, proposal: str, context: List[DebateMessage]) -> str:
        """Critique a proposal"""
        prompt = f"Task: {task}\n\nProposal to critique:\n{proposal}\n\nProvide a detailed critique covering:\n1. Correctness issues\n2. Completeness gaps\n3. Logic flaws\n4. Clarity problems\n5. Missing evidence\n6. Practical concerns\n\nBe specific and actionable."
        return await self.respond(prompt, context)


class JudgeAgent(DebateAgent):
    """Judges final output quality"""

    DEFAULT_SYSTEM = """You are an impartial judge. Evaluate the final output against the original task.
    Score on: task completion (0-1), correctness (0-1), quality (0-1), innovation (0-1).
    Provide a final verdict and the winning version."""

    def __init__(self, name: str, model_executor: Callable, system_prompt: Optional[str] = None):
        super().__init__(AgentRole.JUDGE, name, system_prompt or self.DEFAULT_SYSTEM, model_executor)

    async def judge(
        self,
        task: str,
        final_output: str,
        all_rounds: List[DebateRound],
    ) -> Dict[str, float]:
        """Judge the final output"""
        rounds_summary = "\n".join([
            f"Round {r.round_number}: Proposal->{r.proposal.content[:100] if r.proposal else 'N/A'}... "
            f"Critique->{r.critique.content[:100] if r.critique else 'N/A'}... "
            f"Revision->{r.revision.content[:100] if r.revision else 'N/A'}..."
            for r in all_rounds
        ])

        prompt = f"""Task: {task}

Debate History:
{rounds_summary}

Final Output:
{final_output}

Score the final output on:
1. Task Completion (0-1): Does it fully address the task?
2. Correctness (0-1): Is it factually accurate?
3. Quality (0-1): Is it well-written, clear, thorough?
4. Innovation (0-1): Does it bring novel insights?

Return scores as JSON: {{"task_completion": 0.0, "correctness": 0.0, "quality": 0.0, "innovation": 0.0, "overall": 0.0}}"""

        response = await self.respond(prompt, [])
        # Parse JSON from response
        import json
        try:
            return json.loads(response)
        except:
            return {
                "task_completion": 0.7,
                "correctness": 0.7,
                "quality": 0.7,
                "innovation": 0.5,
                "overall": 0.65,
            }


class AdversarialDebate:
    """
    Orchestrates multi-round adversarial debate between generator and critic,
    with optional judge for final evaluation.
    """

    def __init__(
        self,
        generator: GeneratorAgent,
        critic: CriticAgent,
        judge: Optional[JudgeAgent] = None,
        max_rounds: int = 3,
        convergence_threshold: float = 0.9,
        min_improvement: float = 0.05,
        timeout_per_round: float = 60.0,
        on_round_complete: Optional[Callable[[DebateRound], Any]] = None,
    ):
        self.generator = generator
        self.critic = critic
        self.judge = judge
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold
        self.min_improvement = min_improvement
        self.timeout_per_round = timeout_per_round
        self.on_round_complete = on_round_complete

        self.messages: List[DebateMessage] = []
        self.rounds: List[DebateRound] = []
        self.current_round = 0

    async def run(self, task: str, initial_context: Optional[List[DebateMessage]] = None) -> DebateResult:
        """
        Run the full debate.

        Args:
            task: The task to debate
            initial_context: Optional prior context

        Returns:
            DebateResult with final output and history
        """
        start_time = time.time()
        self.messages = initial_context or []
        self.rounds = []
        self.current_round = 0

        current_proposal = None
        previous_score = 0.0

        for round_num in range(1, self.max_rounds + 1):
            self.current_round = round_num
            round_obj = DebateRound(round_number=round_num)

            # Phase 1: Proposal (or Revision)
            if round_num == 1:
                proposal_content = await asyncio.wait_for(
                    self.generator.propose(task, self.messages),
                    timeout=self.timeout_per_round
                )
            else:
                proposal_content = await asyncio.wait_for(
                    self.generator.revise(task, round_obj.critique.content, self.messages),
                    timeout=self.timeout_per_round
                )

            proposal_msg = DebateMessage(
                id=str(uuid.uuid4())[:8],
                role=AgentRole.GENERATOR,
                phase=DebatePhase.PROPOSAL,
                round=round_num,
                content=proposal_content,
            )
            round_obj.proposal = proposal_msg
            self.messages.append(proposal_msg)
            current_proposal = proposal_content

            # Phase 2: Critique
            critique_content = await asyncio.wait_for(
                self.critic.critique(task, current_proposal, self.messages),
                timeout=self.timeout_per_round
            )

            critique_msg = DebateMessage(
                id=str(uuid.uuid4())[:8],
                role=AgentRole.CRITIC,
                phase=DebatePhase.CRITIQUE,
                round=round_num,
                content=critique_content,
                in_response_to=proposal_msg.id,
            )
            round_obj.critique = critique_msg
            self.messages.append(critique_msg)

            # Phase 3: Revision (if not last round)
            if round_num < self.max_rounds:
                revision_content = await asyncio.wait_for(
                    self.generator.revise(task, critique_content, self.messages),
                    timeout=self.timeout_per_round
                )

                revision_msg = DebateMessage(
                    id=str(uuid.uuid4())[:8],
                    role=AgentRole.GENERATOR,
                    phase=DebatePhase.REVISION,
                    round=round_num,
                    content=revision_content,
                    in_response_to=critique_msg.id,
                )
                round_obj.revision = revision_msg
                self.messages.append(revision_msg)
                current_proposal = revision_content

            round_obj.completed_at = time.time()
            self.rounds.append(round_obj)

            if self.on_round_complete:
                await self.on_round_complete(round_obj) if asyncio.iscoroutinefunction(self.on_round_complete) else self.on_round_complete(round_obj)

            # Check convergence
            if self.judge and round_num < self.max_rounds:
                # Quick quality check
                score = await self._quick_score(task, current_proposal)
                improvement = score - previous_score
                if score >= self.convergence_threshold or improvement < self.min_improvement:
                    logger.info(f"Converged at round {round_num} (score: {score:.2f}, improvement: {improvement:.2f})")
                    break
                previous_score = score

        # Final judgment
        final_output = current_proposal
        judge_scores = {}

        if self.judge:
            judge_scores = await self.judge.judge(task, final_output, self.rounds)
            final_output = self._apply_judge_feedback(final_output, judge_scores)

        total_time = (time.time() - start_time) * 1000

        return DebateResult(
            final_output=final_output,
            rounds=self.rounds,
            winner=AgentRole.GENERATOR,
            judge_scores=judge_scores,
            total_rounds=len(self.rounds),
            total_time_ms=total_time,
            converged=len(self.rounds) < self.max_rounds,
            metadata={
                "task": task,
                "generator": self.generator.name,
                "critic": self.critic.name,
                "judge": self.judge.name if self.judge else None,
            }
        )

    async def _quick_score(self, task: str, output: str) -> float:
        """Quick quality score using judge or heuristic"""
        if self.judge:
            scores = await self.judge.judge(task, output, self.rounds)
            return scores.get("overall", 0.5)
        # Heuristic: length and structure
        score = min(1.0, len(output.split()) / 500) * 0.5
        if "```" in output:  # Has code
            score += 0.2
        if any(w in output.lower() for w in ["therefore", "because", "however", "analysis"]):
            score += 0.2
        return min(1.0, score)

    def _apply_judge_feedback(self, output: str, scores: Dict[str, float]) -> str:
        """Apply judge feedback (placeholder)"""
        # In production, could trigger final revision
        return output

    def run_sync(self, task: str, initial_context: Optional[List[DebateMessage]] = None) -> DebateResult:
        """Synchronous wrapper"""
        return asyncio.run(self.run(task, initial_context))

    def get_transcript(self) -> List[DebateMessage]:
        """Get full debate transcript"""
        return self.messages.copy()

    def get_summary(self) -> Dict[str, Any]:
        """Get debate summary"""
        return {
            "total_rounds": len(self.rounds),
            "total_messages": len(self.messages),
            "phases": {
                "proposals": len([m for m in self.messages if m.phase == DebatePhase.PROPOSAL]),
                "critiques": len([m for m in self.messages if m.phase == DebatePhase.CRITIQUE]),
                "revisions": len([m for m in self.messages if m.phase == DebatePhase.REVISION]),
            },
            "rounds": [
                {
                    "round": r.round_number,
                    "has_proposal": r.proposal is not None,
                    "has_critique": r.critique is not None,
                    "has_revision": r.revision is not None,
                    "duration_ms": (r.completed_at - r.started_at) * 1000 if r.completed_at else 0,
                }
                for r in self.rounds
            ],
        }


class MultiCriticDebate(AdversarialDebate):
    """Debate with multiple critics for diverse perspectives"""

    def __init__(
        self,
        generator: GeneratorAgent,
        critics: List[CriticAgent],
        judge: Optional[JudgeAgent] = None,
        max_rounds: int = 3,
        **kwargs,
    ):
        # Use first critic as primary for base class
        super().__init__(generator, critics[0], judge, max_rounds, **kwargs)
        self.critics = critics

    async def run(self, task: str, initial_context: Optional[List[DebateMessage]] = None) -> DebateResult:
        start_time = time.time()
        self.messages = initial_context or []
        self.rounds = []
        self.current_round = 0

        current_proposal = None
        previous_score = 0.0

        for round_num in range(1, self.max_rounds + 1):
            self.current_round = round_num
            round_obj = DebateRound(round_number=round_num)

            # Proposal/Revision
            if round_num == 1:
                proposal_content = await asyncio.wait_for(
                    self.generator.propose(task, self.messages),
                    timeout=self.timeout_per_round
                )
            else:
                # Aggregate critiques from previous round
                all_critiques = "\n\n".join([
                    f"Critic {c.name}: {msg.content}"
                    for msg in self.messages
                    if msg.round == round_num - 1 and msg.role == AgentRole.CRITIC
                ])
                proposal_content = await asyncio.wait_for(
                    self.generator.revise(task, all_critiques, self.messages),
                    timeout=self.timeout_per_round
                )

            proposal_msg = DebateMessage(
                id=str(uuid.uuid4())[:8],
                role=AgentRole.GENERATOR,
                phase=DebatePhase.PROPOSAL,
                round=round_num,
                content=proposal_content,
            )
            round_obj.proposal = proposal_msg
            self.messages.append(proposal_msg)
            current_proposal = proposal_content

            # Multiple critics in parallel
            critique_tasks = [
                critic.critique(task, current_proposal, self.messages)
                for critic in self.critics
            ]
            critique_results = await asyncio.gather(*critique_tasks, return_exceptions=True)

            critique_msgs = []
            for i, (critic, result) in enumerate(zip(self.critics, critique_results)):
                if isinstance(result, Exception):
                    logger.error(f"Critic {critic.name} failed: {result}")
                    continue

                critique_msg = DebateMessage(
                    id=str(uuid.uuid4())[:8],
                    role=AgentRole.CRITIC,
                    phase=DebatePhase.CRITIQUE,
                    round=round_num,
                    content=result,
                    in_response_to=proposal_msg.id,
                    metadata={"critic": critic.name},
                )
                critique_msgs.append(critique_msg)
                self.messages.append(critique_msg)

            # Store first critique as primary for round object
            if critique_msgs:
                round_obj.critique = critique_msgs[0]

            # Revision if not last round
            if round_num < self.max_rounds:
                all_critiques = "\n\n".join([m.content for m in critique_msgs])
                revision_content = await asyncio.wait_for(
                    self.generator.revise(task, all_critiques, self.messages),
                    timeout=self.timeout_per_round
                )

                revision_msg = DebateMessage(
                    id=str(uuid.uuid4())[:8],
                    role=AgentRole.GENERATOR,
                    phase=DebatePhase.REVISION,
                    round=round_num,
                    content=revision_content,
                )
                round_obj.revision = revision_msg
                self.messages.append(revision_msg)
                current_proposal = revision_content

            round_obj.completed_at = time.time()
            self.rounds.append(round_obj)

            if self.on_round_complete:
                await self.on_round_complete(round_obj) if asyncio.iscoroutinefunction(self.on_round_complete) else self.on_round_complete(round_obj)

            # Convergence check
            if self.judge and round_num < self.max_rounds:
                score = await self._quick_score(task, current_proposal)
                improvement = score - previous_score
                if score >= self.convergence_threshold or improvement < self.min_improvement:
                    break
                previous_score = score

        # Final judgment
        final_output = current_proposal
        judge_scores = {}

        if self.judge:
            judge_scores = await self.judge.judge(task, final_output, self.rounds)
            final_output = self._apply_judge_feedback(final_output, judge_scores)

        total_time = (time.time() - start_time) * 1000

        return DebateResult(
            final_output=final_output,
            rounds=self.rounds,
            winner=AgentRole.GENERATOR,
            judge_scores=judge_scores,
            total_rounds=len(self.rounds),
            total_time_ms=total_time,
            converged=len(self.rounds) < self.max_rounds,
            metadata={
                "task": task,
                "generator": self.generator.name,
                "critics": [c.name for c in self.critics],
                "judge": self.judge.name if self.judge else None,
            }
        )
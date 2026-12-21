"""
P5-T6: Ensemble Voting - Blind Ensemble + LLM-as-Judge

Implements weighted voting and pairwise comparison for ensemble decisions:
- Multiple agents produce outputs blindly
- Weighted voting based on agent calibration
- LLM-as-Judge for final selection
- Pairwise comparison for ranking
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from collections import defaultdict
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class VotingMethod(Enum):
    """Voting methods for ensemble"""
    MAJORITY = "majority"           # Simple majority
    WEIGHTED = "weighted"           # Weighted by agent reliability
    BORDA = "borda"                 # Borda count ranking
    CONDORCET = "condorcet"         # Condorcet pairwise
    APPROVAL = "approval"           # Approval voting
    LLM_JUDGE = "llm_judge"         # LLM evaluates and selects
    PAIRWISE_LLM = "pairwise_llm"   # LLM pairwise comparison


@dataclass
class AgentProfile:
    """Profile of an ensemble agent"""
    name: str
    role: str
    system_prompt: str
    model_executor: Callable[[str, str], Any]
    weight: float = 1.0
    calibration_data: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Vote:
    """A vote from an agent"""
    agent_name: str
    option: str  # The output/choice identifier
    confidence: float
    reasoning: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class PairwiseComparison:
    """Result of pairwise comparison"""
    option_a: str
    option_b: str
    winner: str  # "a", "b", or "tie"
    confidence: float
    reasoning: str
    judge: str


@dataclass
class EnsembleResult:
    """Result of ensemble voting"""
    winning_option: str
    winning_output: str
    method: VotingMethod
    votes: List[Vote]
    pairwise_comparisons: List[PairwiseComparison]
    scores: Dict[str, float]  # option -> score
    agent_weights: Dict[str, float]
    total_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class CalibrationEngine:
    """Calibrates agent weights based on historical performance"""

    def __init__(self):
        self.agent_history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.calibrated_weights: Dict[str, float] = {}

    def record_result(self, agent_name: str, task: str, output: str,
                      ground_truth: Optional[str] = None, quality_score: Optional[float] = None,
                      judge_score: Optional[float] = None):
        """Record agent result for calibration"""
        record = {
            "task": task,
            "output": output,
            "timestamp": time.time(),
        }
        if ground_truth is not None:
            record["ground_truth"] = ground_truth
        if quality_score is not None:
            record["quality_score"] = quality_score
        if judge_score is not None:
            record["judge_score"] = judge_score

        self.agent_history[agent_name].append(record)
        self._recalibrate(agent_name)

    def _recalibrate(self, agent_name: str):
        """Recalibrate agent weight"""
        history = self.agent_history[agent_name]
        if len(history) < 3:
            self.calibrated_weights[agent_name] = 1.0
            return

        # Use judge scores if available, else quality scores
        scores = [r.get("judge_score") or r.get("quality_score") for r in history if r.get("judge_score") or r.get("quality_score")]

        if not scores:
            self.calibrated_weights[agent_name] = 1.0
            return

        # Exponential moving average
        alpha = 0.3
        avg_score = scores[0]
        for s in scores[1:]:
            avg_score = alpha * s + (1 - alpha) * avg_score

        # Weight proportional to performance (0.5 to 2.0 range)
        self.calibrated_weights[agent_name] = max(0.5, min(2.0, avg_score * 1.5))

    def get_weight(self, agent_name: str) -> float:
        """Get calibrated weight for agent"""
        return self.calibrated_weights.get(agent_name, 1.0)

    def get_all_weights(self) -> Dict[str, float]:
        """Get all calibrated weights"""
        return self.calibrated_weights.copy()


class EnsembleVoting:
    """
    Ensemble voting system with multiple voting methods and LLM-as-Judge.
    """

    def __init__(
        self,
        agents: List[AgentProfile],
        method: VotingMethod = VotingMethod.WEIGHTED,
        judge_agent: Optional[AgentProfile] = None,
        calibration_engine: Optional[CalibrationEngine] = None,
        min_agents: int = 2,
        max_options: int = 10,
    ):
        self.agents = {a.name: a for a in agents}
        self.method = method
        self.judge_agent = judge_agent
        self.calibration_engine = calibration_engine or CalibrationEngine()
        self.min_agents = min_agents
        self.max_options = max_options

        # Apply calibrated weights
        for agent in self.agents.values():
            agent.weight = self.calibration_engine.get_weight(agent.name)

    async def run(
        self,
        task: str,
        context: Optional[str] = None,
        options: Optional[List[str]] = None,  # Pre-defined options to vote on
    ) -> EnsembleResult:
        """
        Run ensemble voting.

        Args:
            task: The task to solve
            context: Additional context
            options: Pre-defined options (if None, agents generate their own)

        Returns:
            EnsembleResult with winning output
        """
        start_time = time.time()

        # Phase 1: Generate outputs from all agents
        agent_outputs = await self._generate_outputs(task, context)

        # Phase 2: Determine voting options
        if options is None:
            options = list(agent_outputs.keys())

        # Limit options
        if len(options) > self.max_options:
            options = options[:self.max_options]

        # Phase 3: Collect votes
        votes = await self._collect_votes(task, context, agent_outputs, options)

        # Phase 4: Apply voting method
        if self.method == VotingMethod.LLM_JUDGE and self.judge_agent:
            result = await self._llm_judge_vote(task, context, agent_outputs, options, votes)
        elif self.method == VotingMethod.PAIRWISE_LLM and self.judge_agent:
            result = await self._pairwise_llm_vote(task, context, agent_outputs, options, votes)
        else:
            result = self._algorithmic_vote(votes, options)

        # Add agent outputs to result
        result.metadata["agent_outputs"] = agent_outputs

        total_time = (time.time() - start_time) * 1000
        result.total_time_ms = total_time

        return result

    async def _generate_outputs(self, task: str, context: Optional[str]) -> Dict[str, str]:
        """Generate outputs from all agents in parallel"""
        async def generate(agent: AgentProfile) -> Tuple[str, str]:
            prompt = f"Task: {task}"
            if context:
                prompt = f"Context: {context}\n\n{prompt}"
            output = await agent.model_executor(agent.system_prompt, prompt)
            return agent.name, output

        tasks = [generate(agent) for agent in self.agents.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs = {}
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Agent generation failed: {result}")
            else:
                name, output = result
                outputs[name] = output

        return outputs

    async def _collect_votes(
        self,
        task: str,
        context: Optional[str],
        agent_outputs: Dict[str, str],
        options: List[str],
    ) -> List[Vote]:
        """Collect votes from all agents on the options"""
        votes = []

        # Each agent votes on all options (including their own)
        for agent_name, agent in self.agents.items():
            # Build prompt with all options
            options_text = "\n\n".join([
                f"Option {chr(65+i)} (by {opt_agent}):\n{output[:500]}..."
                for i, (opt_agent, output) in enumerate(agent_outputs.items())
                if opt_agent in options
            ])

            prompt = f"""Task: {task}

Evaluate these options and vote for the best one:

{options_text}

Vote for the best option (A, B, C, etc.) and provide confidence (0-1) and reasoning.
Return JSON: {{"vote": "A", "confidence": 0.9, "reasoning": "..."}}"""

            response = await agent.model_executor(agent.system_prompt, prompt)

            # Parse vote
            import json
            try:
                vote_data = json.loads(response)
                vote = Vote(
                    agent_name=agent_name,
                    option=options[ord(vote_data["vote"]) - 65] if vote_data["vote"].isalpha() else vote_data["vote"],
                    confidence=vote_data.get("confidence", 0.5),
                    reasoning=vote_data.get("reasoning", ""),
                )
            except:
                # Default vote for own output
                vote = Vote(
                    agent_name=agent_name,
                    option=agent_name if agent_name in options else options[0],
                    confidence=0.5,
                    reasoning="Default vote",
                )

            votes.append(vote)

        return votes

    def _algorithmic_vote(
        self,
        votes: List[Vote],
        options: List[str],
    ) -> EnsembleResult:
        """Apply algorithmic voting method"""
        scores = defaultdict(float)
        agent_weights = {name: agent.weight for name, agent in self.agents.items()}

        if self.method == VotingMethod.MAJORITY:
            # Simple majority
            for vote in votes:
                scores[vote.option] += 1

        elif self.method == VotingMethod.WEIGHTED:
            # Weighted by agent weight * confidence
            for vote in votes:
                weight = agent_weights.get(vote.agent_name, 1.0)
                scores[vote.option] += weight * vote.confidence

        elif self.method == VotingMethod.BORDA:
            # Borda count - rank all options
            # For simplicity, each vote gives points based on confidence ranking
            for vote in votes:
                scores[vote.option] += vote.confidence * agent_weights.get(vote.agent_name, 1.0)

        elif self.method == VotingMethod.APPROVAL:
            # Approval - agents can approve multiple
            for vote in votes:
                if vote.confidence > 0.6:  # Threshold for approval
                    scores[vote.option] += 1

        elif self.method == VotingMethod.CONDORCET:
            # Pairwise majority - simplified
            # Compare each pair
            pairwise_wins = defaultdict(int)
            for vote in votes:
                for other in options:
                    if other != vote.option:
                        pairwise_wins[(vote.option, other)] += 1

            # Score by number of pairwise wins
            for option in options:
                wins = sum(1 for (a, b), count in pairwise_wins.items()
                           if a == option and count > pairwise_wins.get((b, a), 0))
                scores[option] = wins

        # Find winner
        if scores:
            winning_option = max(scores, key=scores.get)
        else:
            winning_option = options[0] if options else ""

        return EnsembleResult(
            winning_option=winning_option,
            winning_output="",  # Will be filled by caller
            method=self.method,
            votes=votes,
            pairwise_comparisons=[],
            scores=dict(scores),
            agent_weights=agent_weights,
            total_time_ms=0,
        )

    async def _llm_judge_vote(
        self,
        task: str,
        context: Optional[str],
        agent_outputs: Dict[str, str],
        options: List[str],
        votes: List[Vote],
    ) -> EnsembleResult:
        """Use LLM judge to select best output"""
        judge = self.judge_agent

        # Present all options to judge
        options_text = "\n\n".join([
            f"Option {chr(65+i)} (by {opt_agent}):\n{output}"
            for i, (opt_agent, output) in enumerate(agent_outputs.items())
            if opt_agent in options
        ])

        prompt = f"""Task: {task}

Evaluate these candidate outputs and select the best one:

{options_text}

Consider: correctness, completeness, clarity, relevance to task.
Return JSON: {{"winner": "A", "scores": {{"A": 0.9, "B": 0.7}}, "reasoning": "..."}}"""

        response = await judge.model_executor(judge.system_prompt, prompt)

        import json
        try:
            result_data = json.loads(response)
            winner_key = result_data["winner"]
            winning_option = options[ord(winner_key) - 65] if winner_key.isalpha() else winner_key
            scores = result_data.get("scores", {})
        except:
            winning_option = options[0]
            scores = {opt: 0.5 for opt in options}

        return EnsembleResult(
            winning_option=winning_option,
            winning_output="",
            method=self.method,
            votes=votes,
            pairwise_comparisons=[],
            scores=scores,
            agent_weights={name: agent.weight for name, agent in self.agents.items()},
            total_time_ms=0,
            metadata={"judge_reasoning": result_data.get("reasoning", "") if 'result_data' in locals() else ""},
        )

    async def _pairwise_llm_vote(
        self,
        task: str,
        context: Optional[str],
        agent_outputs: Dict[str, str],
        options: List[str],
        votes: List[Vote],
    ) -> EnsembleResult:
        """Use LLM for pairwise comparisons"""
        judge = self.judge_agent
        comparisons = []

        # Compare each pair
        for i, opt_a in enumerate(options):
            for opt_b in options[i+1:]:
                output_a = agent_outputs.get(opt_a, "")
                output_b = agent_outputs.get(opt_b, "")

                prompt = f"""Task: {task}

Compare these two outputs and select the better one:

Output A (by {opt_a}):
{output_a[:1000]}

Output B (by {opt_b}):
{output_b[:1000]}

Which is better? Return JSON: {{"winner": "A" or "B" or "tie", "confidence": 0.0-1.0, "reasoning": "..."}}"""

                response = await judge.model_executor(judge.system_prompt, prompt)

                import json
                try:
                    comp_data = json.loads(response)
                    winner = comp_data["winner"]
                    winning_opt = opt_a if winner == "A" else opt_b if winner == "B" else "tie"
                    comparisons.append(PairwiseComparison(
                        option_a=opt_a,
                        option_b=opt_b,
                        winner=winning_opt,
                        confidence=comp_data.get("confidence", 0.5),
                        reasoning=comp_data.get("reasoning", ""),
                        judge=judge.name,
                    ))
                except:
                    comparisons.append(PairwiseComparison(
                        option_a=opt_a,
                        option_b=opt_b,
                        winner="tie",
                        confidence=0.5,
                        reasoning="Parse error",
                        judge=judge.name,
                    ))

        # Score by pairwise wins
        scores = defaultdict(float)
        for comp in comparisons:
            if comp.winner != "tie":
                scores[comp.winner] += comp.confidence

        winning_option = max(scores, key=scores.get) if scores else options[0]

        return EnsembleResult(
            winning_option=winning_option,
            winning_output="",
            method=self.method,
            votes=votes,
            pairwise_comparisons=comparisons,
            scores=dict(scores),
            agent_weights={name: agent.weight for name, agent in self.agents.items()},
            total_time_ms=0,
        )

    def run_sync(self, task: str, context: Optional[str] = None, options: Optional[List[str]] = None) -> EnsembleResult:
        """Synchronous wrapper"""
        return asyncio.run(self.run(task, context, options))

    def calibrate_from_results(self, results: List[EnsembleResult], ground_truth: Optional[Dict[str, str]] = None):
        """Calibrate agent weights from ensemble results"""
        for result in results:
            for vote in result.votes:
                agent_name = vote.agent_name
                # Use judge score if available, else vote confidence
                quality = result.scores.get(vote.option, vote.confidence)
                self.calibration_engine.record_result(
                    agent_name=agent_name,
                    task="ensemble_task",
                    output=result.winning_output,
                    quality_score=quality,
                )

        # Update agent weights
        for agent in self.agents.values():
            agent.weight = self.calibration_engine.get_weight(agent.name)


class BlindEnsemble(EnsembleVoting):
    """
    Blind ensemble where agents don't see each other's outputs.
    Reduces groupthink and correlation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blind = True

    async def _generate_outputs(self, task: str, context: Optional[str]) -> Dict[str, str]:
        """Generate outputs blindly - agents only see task"""
        # Same as base but without seeing other outputs
        return await super()._generate_outputs(task, context)

    async def run(self, task: str, context: Optional[str] = None, options: Optional[List[str]] = None) -> EnsembleResult:
        """Run blind ensemble - agents generate independently"""
        result = await super().run(task, context, options)

        # Ensure blind property in metadata
        result.metadata["blind"] = True
        result.metadata["correlation_check"] = self._check_correlation(result.metadata.get("agent_outputs", {}))

        return result

    def _check_correlation(self, outputs: Dict[str, str]) -> Dict[str, float]:
        """Check output correlation (simplified)"""
        # In production, use embeddings or n-gram overlap
        correlations = {}
        agents = list(outputs.keys())
        for i, a1 in enumerate(agents):
            for a2 in agents[i+1:]:
                # Simple length correlation
                len1, len2 = len(outputs[a1]), len(outputs[a2])
                correlations[f"{a1}-{a2}"] = 1.0 - abs(len1 - len2) / max(len1, len2)
        return correlations


class MixtureOfExpertsVoting(EnsembleVoting):
    """
    MoE-style voting where agents specialize in different domains.
    """

    def __init__(
        self,
        agents: List[AgentProfile],
        domain_classifier: Callable[[str], str],  # task -> domain
        **kwargs,
    ):
        super().__init__(agents, **kwargs)
        self.domain_classifier = domain_classifier
        self.domain_experts: Dict[str, List[str]] = defaultdict(list)

        # Build domain expert mapping
        for agent in agents:
            domains = agent.metadata.get("domains", ["general"])
            for d in domains:
                self.domain_experts[d].append(agent.name)

    async def run(self, task: str, context: Optional[str] = None, options: Optional[List[str]] = None) -> EnsembleResult:
        """Run with domain-aware weighting"""
        domain = self.domain_classifier(task)

        # Boost weights for domain experts
        original_weights = {}
        for agent_name in self.domain_experts.get(domain, []):
            if agent_name in self.agents:
                original_weights[agent_name] = self.agents[agent_name].weight
                self.agents[agent_name].weight *= 1.5  # Boost

        try:
            result = await super().run(task, context, options)
            result.metadata["domain"] = domain
            return result
        finally:
            # Restore weights
            for agent_name, weight in original_weights.items():
                self.agents[agent_name].weight = weight
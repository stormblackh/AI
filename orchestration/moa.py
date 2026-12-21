"""
P5-T11: Mixture-of-Agents (MoA) - Layered Proposer-Aggregator

Implements Mixture-of-Agents architecture:
- Multiple layers of proposers generating diverse outputs
- Aggregators synthesizing and refining
- Quality improves per layer
- Configurable layer topology
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MoAAgentRole(Enum):
    """Agent roles in MoA"""
    PROPOSER = "proposer"
    AGGREGATOR = "aggregator"
    CRITIC = "critic"
    REFINER = "refiner"


@dataclass
class AgentConfig:
    """Configuration for an MoA agent"""
    name: str
    role: MoAAgentRole
    system_prompt: str
    model_executor: Callable[[str, str], Any]  # (system, user) -> response
    weight: float = 1.0
    temperature: float = 0.7
    max_tokens: int = 2000
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProposerResult:
    """Result from a proposer"""
    agent_name: str
    layer: int
    content: str
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class AggregatorResult:
    """Result from an aggregator"""
    agent_name: str
    layer: int
    content: str
    sources: List[str]  # Proposer names that contributed
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MoALayer:
    """A layer in the MoA architecture"""
    layer_id: int
    proposers: List[AgentConfig]
    aggregators: List[AgentConfig]
    critics: List[AgentConfig] = field(default_factory=list)
    refiners: List[AgentConfig] = field(default_factory=list)

    # Layer behavior
    num_proposals_per_agent: int = 1
    aggregation_strategy: str = "synthesize"  # "synthesize", "vote", "rank", "consensus"
    require_consensus: bool = False
    min_agreement: float = 0.6


@dataclass
class MoAResult:
    """Final MoA result"""
    final_output: str
    layers: List[Dict[str, Any]]
    total_proposals: int
    total_layers: int
    total_time_ms: float
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class MixtureOfAgents:
    """
    Mixture-of-Agents orchestrator.

    Architecture:
    Layer 1: Multiple proposers generate diverse initial responses
    Layer 2: Aggregators synthesize proposals into refined responses
    Layer 3: Optional critics evaluate and refiners improve
    ...
    Final: Best output selected
    """

    def __init__(
        self,
        layers: List[MoALayer],
        final_selector: Optional[Callable[[List[str]], Any]] = None,
        max_parallel: int = 10,
        layer_timeout: float = 60.0,
        on_layer_complete: Optional[Callable[[int, List[Any]], Any]] = None,
    ):
        self.layers = layers
        self.final_selector = final_selector
        self.max_parallel = max_parallel
        self.layer_timeout = layer_timeout
        self.on_layer_complete = on_layer_complete

        self.semaphore = asyncio.Semaphore(max_parallel)
        self.execution_history: List[Dict[str, Any]] = []

    async def run(
        self,
        task: str,
        context: Optional[str] = None,
        initial_proposals: Optional[List[str]] = None,
    ) -> MoAResult:
        """
        Run the MoA pipeline.

        Args:
            task: The task to solve
            context: Additional context
            initial_proposals: Optional initial proposals to seed layer 1

        Returns:
            MoAResult with final output and layer history
        """
        start_time = time.time()
        all_layer_results = []
        current_proposals = initial_proposals or []

        for layer_idx, layer in enumerate(self.layers):
            layer_start = time.time()
            logger.info(f"Running MoA layer {layer_idx + 1}/{len(self.layers)}")

            # Run proposers
            if layer.proposers:
                proposals = await self._run_proposers(layer, task, context, current_proposals)
                current_proposals = [p.content for p in proposals]

            # Run critics if any
            if layer.critics and current_proposals:
                critiques = await self._run_critics(layer, task, current_proposals)
                # Attach critiques to proposals (simplified)
                for prop, critique in zip(current_proposals, critiques):
                    pass  # In production, merge critique info

            # Run refiners if any
            if layer.refiners and current_proposals:
                refined = await self._run_refiners(layer, task, current_proposals)
                current_proposals = refined

            # Run aggregators
            if layer.aggregators:
                aggregated = await self._run_aggregators(layer, task, context, current_proposals)
                current_proposals = [a.content for a in aggregated]

            layer_time = (time.time() - layer_start) * 1000

            layer_result = {
                "layer": layer_idx,
                "num_proposals": len(current_proposals),
                "proposals": current_proposals.copy(),
                "time_ms": layer_time,
            }
            all_layer_results.append(layer_result)

            if self.on_layer_complete:
                await self.on_layer_complete(layer_idx, current_proposals) if asyncio.iscoroutinefunction(self.on_layer_complete) else self.on_layer_complete(layer_idx, current_proposals)

            logger.info(f"Layer {layer_idx + 1} completed in {layer_time:.1f}ms with {len(current_proposals)} proposals")

        # Final selection
        final_output = await self._select_final(task, current_proposals)
        total_time = (time.time() - start_time) * 1000

        return MoAResult(
            final_output=final_output,
            layers=all_layer_results,
            total_proposals=sum(l["num_proposals"] for l in all_layer_results),
            total_layers=len(self.layers),
            total_time_ms=total_time,
            confidence=0.8,  # Would compute from layer confidences
            metadata={
                "task": task,
                "num_layers": len(self.layers),
            }
        )

    async def _run_proposers(
        self,
        layer: MoALayer,
        task: str,
        context: Optional[str],
        previous_proposals: List[str],
    ) -> List[ProposerResult]:
        """Run all proposers in parallel"""
        tasks = []

        for proposer in layer.proposers:
            for i in range(layer.num_proposals_per_agent):
                task_coro = self._run_single_proposer(proposer, task, context, previous_proposals, i)
                tasks.append(task_coro)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        proposals = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Proposer failed: {result}")
            else:
                proposals.append(result)

        return proposals

    async def _run_single_proposer(
        self,
        proposer: AgentConfig,
        task: str,
        context: Optional[str],
        previous_proposals: List[str],
        proposal_index: int,
    ) -> ProposerResult:
        """Run a single proposer"""
        async with self.semaphore:
            # Build prompt
            prompt = self._build_proposer_prompt(proposer, task, context, previous_proposals, proposal_index)

            response = await proposer.model_executor(proposer.system_prompt, prompt)

            return ProposerResult(
                agent_name=proposer.name,
                layer=0,  # Will be set by caller
                content=response,
                confidence=0.7,  # Would extract from response
                metadata={"proposal_index": proposal_index},
            )

    def _build_proposer_prompt(
        self,
        proposer: AgentConfig,
        task: str,
        context: Optional[str],
        previous_proposals: List[str],
        index: int,
    ) -> str:
        """Build prompt for proposer"""
        prompt = f"Task: {task}\n"

        if context:
            prompt += f"Context: {context}\n"

        if previous_proposals:
            prompt += "\nPrevious layer proposals:\n"
            for i, prop in enumerate(previous_proposals):
                prompt += f"\nProposal {i+1}:\n{prop[:500]}...\n"

        prompt += f"\nGenerate proposal #{index + 1}. Be creative and thorough."
        return prompt

    async def _run_aggregators(
        self,
        layer: MoALayer,
        task: str,
        context: Optional[str],
        proposals: List[str],
    ) -> List[AggregatorResult]:
        """Run aggregators to synthesize proposals"""
        tasks = []

        for aggregator in layer.aggregators:
            task_coro = self._run_single_aggregator(aggregator, task, context, proposals, layer.aggregation_strategy)
            tasks.append(task_coro)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        aggregated = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Aggregator failed: {result}")
            else:
                aggregated.append(result)

        return aggregated

    async def _run_single_aggregator(
        self,
        aggregator: AgentConfig,
        task: str,
        context: Optional[str],
        proposals: List[str],
        strategy: str,
    ) -> AggregatorResult:
        """Run a single aggregator"""
        async with self.semaphore:
            prompt = self._build_aggregator_prompt(aggregator, task, context, proposals, strategy)

            response = await aggregator.model_executor(aggregator.system_prompt, prompt)

            return AggregatorResult(
                agent_name=aggregator.name,
                layer=0,
                content=response,
                sources=[f"proposal_{i}" for i in range(len(proposals))],
                confidence=0.8,
            )

    def _build_aggregator_prompt(
        self,
        aggregator: AgentConfig,
        task: str,
        context: Optional[str],
        proposals: List[str],
        strategy: str,
    ) -> str:
        """Build prompt for aggregator"""
        prompt = f"Task: {task}\n"

        if context:
            prompt += f"Context: {context}\n"

        prompt += f"\nSynthesize these {len(proposals)} proposals using {strategy} strategy:\n\n"

        for i, prop in enumerate(proposals):
            prompt += f"Proposal {i+1}:\n{prop}\n\n"

        if strategy == "synthesize":
            prompt += "Create a comprehensive synthesis that combines the best insights from all proposals."
        elif strategy == "vote":
            prompt += "Select the best proposal and explain why."
        elif strategy == "rank":
            prompt += "Rank proposals from best to worst with justification."
        elif strategy == "consensus":
            prompt += "Find common ground and create a consensus view."

        return prompt

    async def _run_critics(
        self,
        layer: MoALayer,
        task: str,
        proposals: List[str],
    ) -> List[str]:
        """Run critics on proposals"""
        tasks = []

        for critic in layer.critics:
            for prop in proposals:
                task_coro = self._run_single_critic(critic, task, prop)
                tasks.append(task_coro)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        critiques = []
        for result in results:
            if not isinstance(result, Exception):
                critiques.append(result)

        return critiques

    async def _run_single_critic(
        self,
        critic: AgentConfig,
        task: str,
        proposal: str,
    ) -> str:
        """Run a single critic"""
        async with self.semaphore:
            prompt = f"Task: {task}\n\nCritique this proposal:\n{proposal}\n\nProvide specific, actionable feedback."

            response = await critic.model_executor(critic.system_prompt, prompt)
            return response

    async def _run_refiners(
        self,
        layer: MoALayer,
        task: str,
        proposals: List[str],
    ) -> List[str]:
        """Run refiners to improve proposals"""
        tasks = []

        for refiner in layer.refiners:
            for prop in proposals:
                task_coro = self._run_single_refiner(refiner, task, prop)
                tasks.append(task_coro)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        refined = []
        for result in results:
            if not isinstance(result, Exception):
                refined.append(result)

        return refined if refined else proposals

    async def _run_single_refiner(
        self,
        refiner: AgentConfig,
        task: str,
        proposal: str,
    ) -> str:
        """Run a single refiner"""
        async with self.semaphore:
            prompt = f"Task: {task}\n\nImprove this proposal:\n{proposal}\n\nAddress any issues and enhance quality."

            response = await refiner.model_executor(refiner.system_prompt, prompt)
            return response

    async def _select_final(self, task: str, proposals: List[str]) -> str:
        """Select final output from proposals"""
        if not proposals:
            return "No proposals generated"

        if self.final_selector:
            if asyncio.iscoroutinefunction(self.final_selector):
                return await self.final_selector(proposals)
            return self.final_selector(proposals)

        # Default: return the longest/most detailed proposal
        return max(proposals, key=len)

    def run_sync(
        self,
        task: str,
        context: Optional[str] = None,
        initial_proposals: Optional[List[str]] = None,
    ) -> MoAResult:
        """Synchronous wrapper"""
        return asyncio.run(self.run(task, context, initial_proposals))


# Convenience: Create standard MoA configurations
def create_standard_moa(
    proposer_configs: List[AgentConfig],
    aggregator_configs: List[AgentConfig],
    num_layers: int = 3,
    **kwargs,
) -> MixtureOfAgents:
    """Create standard MoA with repeated layers"""
    layers = []
    for i in range(num_layers):
        layer = MoALayer(
            layer_id=i,
            proposers=proposer_configs if i == 0 else [],  # Only first layer has proposers
            aggregators=aggregator_configs,
            aggregation_strategy="synthesize" if i < num_layers - 1 else "consensus",
        )
        layers.append(layer)

    return MixtureOfAgents(layers, **kwargs)


def create_diverse_moa(
    agents: List[AgentConfig],
    num_layers: int = 3,
    **kwargs,
) -> MixtureOfAgents:
    """Create MoA with role diversity per layer"""
    # Split agents by role
    proposers = [a for a in agents if a.role == MoAAgentRole.PROPOSER]
    aggregators = [a for a in agents if a.role == MoAAgentRole.AGGREGATOR]
    critics = [a for a in agents if a.role == MoAAgentRole.CRITIC]
    refiners = [a for a in agents if a.role == MoAAgentRole.REFINER]

    layers = []
    for i in range(num_layers):
        layer = MoALayer(
            layer_id=i,
            proposers=proposers if i == 0 else [],
            aggregators=aggregators,
            critics=critics if i > 0 else [],
            refiners=refiners if i == num_layers - 1 else [],
            aggregation_strategy="synthesize",
        )
        layers.append(layer)

    return MixtureOfAgents(layers, **kwargs)


# Example usage
async def example_moa():
    """Example MoA execution"""
    async def mock_model(system: str, prompt: str) -> str:
        if "proposer" in system.lower():
            return f"Proposal for: {prompt[:50]}... [detailed analysis]"
        elif "aggregator" in system.lower():
            return f"Synthesized: {prompt[:50]}... [combined insights]"
        return "Response"

    agents = [
        AgentConfig("proposer_1", MoAAgentRole.PROPOSER, "You are a creative proposer.", mock_model),
        AgentConfig("proposer_2", MoAAgentRole.PROPOSER, "You are an analytical proposer.", mock_model),
        AgentConfig("aggregator_1", MoAAgentRole.AGGREGATOR, "You synthesize proposals.", mock_model),
    ]

    moa = create_diverse_moa(agents, num_layers=2)

    result = await moa.run("Design a scalable microservices architecture")
    print(f"Final: {result.final_output}")
    print(f"Layers: {result.total_layers}")
    print(f"Total proposals: {result.total_proposals}")

    return result
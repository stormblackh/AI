"""
P18-T7: Curiosity Explorer - Intrinsic motivation

Novelty search (embedding distance), info gain, environment mapping
Integration: memory (P10)

API:
- explore(state) -> action
- update_map(observation)
"""

from __future__ import annotations

import abc
import asyncio
import time
import uuid
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import defaultdict


class ExplorationStrategy(Enum):
    """Exploration strategies."""
    NOVELTY_SEARCH = "novelty_search"       # Maximize embedding distance
    INFO_GAIN = "info_gain"                 # Maximize information gain
    RANDOM = "random"                       # Random exploration
    FRONTIER = "frontier"                   # Explore boundaries
    GOAL_DIRECTED = "goal_directed"         # Explore toward goals


@dataclass
class Observation:
    """Environment observation."""
    observation_id: str
    timestamp: float
    state: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_vector(self) -> np.ndarray:
        """Convert to vector for distance computation."""
        if self.embedding is not None:
            return self.embedding
        # Fallback: hash-based vector
        import hashlib
        content = str(sorted(self.state.items()))
        hash_bytes = hashlib.md5(content.encode()).digest()
        return np.frombuffer(hash_bytes, dtype=np.uint8).astype(np.float32)


@dataclass
class ExplorationAction:
    """Action to take for exploration."""
    action_id: str
    action_type: str
    parameters: Dict[str, Any]
    expected_novelty: float
    expected_info_gain: float
    strategy: ExplorationStrategy
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentMap:
    """Map of explored environment."""
    regions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    visited_states: List[Observation] = field(default_factory=list)
    frontiers: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_observation(self, obs: Observation) -> None:
        self.visited_states.append(obs)
        # Update regions
        region_key = self._get_region_key(obs.state)
        if region_key not in self.regions:
            self.regions[region_key] = {
                "count": 0,
                "first_seen": obs.timestamp,
                "last_seen": obs.timestamp,
                "observations": [],
            }
        region = self.regions[region_key]
        region["count"] += 1
        region["last_seen"] = obs.timestamp
        region["observations"].append(obs.observation_id)

    def _get_region_key(self, state: Dict[str, Any]) -> str:
        # Simple region key from state
        key_parts = []
        for k in sorted(state.keys()):
            v = state[k]
            if isinstance(v, (int, float)):
                key_parts.append(f"{k}:{int(v/10)*10}")  # Bin by 10s
            else:
                key_parts.append(f"{k}:{v}")
        return "|".join(key_parts) if key_parts else "default"

    def get_novelty(self, state: Dict[str, Any], embedding: Optional[np.ndarray] = None) -> float:
        """Compute novelty score for a state."""
        if not self.visited_states:
            return 1.0

        # Compute embedding distance to nearest visited state
        query_vec = embedding if embedding is not None else Observation(
            observation_id="", timestamp=0, state=state
        ).to_vector()

        min_dist = float('inf')
        for obs in self.visited_states[-100:]:  # Check recent 100
            obs_vec = obs.embedding if obs.embedding is not None else obs.to_vector()
            dist = np.linalg.norm(query_vec - obs_vec)
            min_dist = min(min_dist, dist)

        # Normalize (assuming max distance ~ 100 for hash vectors)
        return min(1.0, min_dist / 100.0)

    def get_info_gain(self, state: Dict[str, Any]) -> float:
        """Estimate information gain from visiting state."""
        region_key = self._get_region_key(state)
        region = self.regions.get(region_key)
        if not region:
            return 1.0  # Completely new region

        # Less gain for frequently visited regions
        visit_count = region["count"]
        return 1.0 / (1.0 + np.log(1 + visit_count))


class EmbeddingProvider(abc.ABC):
    """Abstract embedding provider."""

    @abc.abstractmethod
    async def get_embedding(self, state: Dict[str, Any]) -> np.ndarray:
        """Get embedding for state."""
        pass


class HashEmbeddingProvider(EmbeddingProvider):
    """Simple hash-based embedding (no external deps)."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    async def get_embedding(self, state: Dict[str, Any]) -> np.ndarray:
        import hashlib
        content = str(sorted(state.items()))
        hash_bytes = hashlib.md5(content.encode()).digest()
        # Expand to desired dimension
        vec = np.frombuffer(hash_bytes, dtype=np.uint8).astype(np.float32)
        if len(vec) < self.dim:
            vec = np.tile(vec, (self.dim // len(vec)) + 1)[:self.dim]
        return vec / 255.0  # Normalize


class LLMaaSEmbeddingProvider(EmbeddingProvider):
    """Embedding via LLM API (requires sentence-transformers or API)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    async def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise RuntimeError("sentence-transformers not installed")

    async def get_embedding(self, state: Dict[str, Any]) -> np.ndarray:
        await self._load_model()
        text = str(state)
        return self._model.encode(text)


class CuriosityExplorer:
    """
    Curiosity-driven exploration with intrinsic motivation.
    
    Features:
    - Novelty search via embedding distance
    - Information gain estimation
    - Environment mapping
    - Multiple exploration strategies
    - Integration with memory (P10)
    
    API:
    - explore(state) -> ExplorationAction
    - update_map(observation)
    - get_novelty(state)
    - get_info_gain(state)
    """

    def __init__(
        self,
        embedding_provider: Optional[EmbeddingProvider] = None,
        strategy: ExplorationStrategy = ExplorationStrategy.NOVELTY_SEARCH,
        novelty_weight: float = 0.7,
        info_gain_weight: float = 0.3,
        min_novelty_threshold: float = 0.1,
        max_history: int = 10000,
        on_discovery: Optional[Callable[[Observation, float], Any]] = None,
    ):
        self.embedding_provider = embedding_provider or HashEmbeddingProvider()
        self.strategy = strategy
        self.novelty_weight = novelty_weight
        self.info_gain_weight = info_gain_weight
        self.min_novelty_threshold = min_novelty_threshold
        self.max_history = max_history
        self.on_discovery = on_discovery

        self.environment_map = EnvironmentMap()
        self.action_history: List[ExplorationAction] = []
        self.discovery_count = 0
        self._lock = asyncio.Lock()

    async def explore(
        self,
        state: Dict[str, Any],
        available_actions: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> ExplorationAction:
        """
        Choose exploration action based on current state.
        
        Args:
            state: Current environment state
            available_actions: List of available actions with parameters
            context: Additional context
            
        Returns:
            ExplorationAction to take
        """
        async with self._lock:
            # Get embeddings for current state
            current_embedding = await self.embedding_provider.get_embedding(state)

            # Evaluate each action
            best_action = None
            best_score = -1.0

            for action_spec in available_actions:
                # Simulate next state (simplified)
                next_state = self._simulate_next_state(state, action_spec)
                next_embedding = await self.embedding_provider.get_embedding(next_state)

                # Compute scores
                novelty = self.environment_map.get_novelty(next_state, next_embedding)
                info_gain = self.environment_map.get_info_gain(next_state)

                # Combined score based on strategy
                score = self._compute_score(novelty, info_gain, action_spec)

                if score > best_score:
                    best_score = score
                    best_action = ExplorationAction(
                        action_id=f"action_{uuid.uuid4().hex[:8]}",
                        action_type=action_spec.get("type", "unknown"),
                        parameters=action_spec.get("params", {}),
                        expected_novelty=novelty,
                        expected_info_gain=info_gain,
                        strategy=self.strategy,
                        metadata={
                            "score": score,
                            "next_state": next_state,
                            "context": context or {},
                        },
                    )

            if best_action is None and available_actions:
                # Fallback to first action
                action_spec = available_actions[0]
                best_action = ExplorationAction(
                    action_id=f"action_{uuid.uuid4().hex[:8]}",
                    action_type=action_spec.get("type", "unknown"),
                    parameters=action_spec.get("params", {}),
                    expected_novelty=0.0,
                    expected_info_gain=0.0,
                    strategy=self.strategy,
                )

            self.action_history.append(best_action)
            if len(self.action_history) > self.max_history:
                self.action_history = self.action_history[-self.max_history:]

            return best_action

    def _simulate_next_state(
        self,
        current_state: Dict[str, Any],
        action: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Simulate next state after action (simplified)."""
        next_state = current_state.copy()
        action_type = action.get("type", "")
        params = action.get("params", {})

        # Simple simulation rules
        if action_type == "move":
            next_state["x"] = next_state.get("x", 0) + params.get("dx", 0)
            next_state["y"] = next_state.get("y", 0) + params.get("dy", 0)
        elif action_type == "observe":
            next_state["observed"] = next_state.get("observed", []) + [params.get("target", "unknown")]
        elif action_type == "interact":
            next_state[f"interacted_{params.get('object', 'unknown')}"] = True

        return next_state

    def _compute_score(
        self,
        novelty: float,
        info_gain: float,
        action: Dict[str, Any],
    ) -> float:
        """Compute combined exploration score."""
        if self.strategy == ExplorationStrategy.NOVELTY_SEARCH:
            return novelty
        elif self.strategy == ExplorationStrategy.INFO_GAIN:
            return info_gain
        elif self.strategy == ExplorationStrategy.FRONTIER:
            # Prefer actions leading to frontiers
            return novelty * 0.6 + info_gain * 0.4
        elif self.strategy == ExplorationStrategy.GOAL_DIRECTED:
            # Would need goal info - fallback to novelty
            return novelty
        else:  # RANDOM or default
            return self.novelty_weight * novelty + self.info_gain_weight * info_gain

    async def update_map(self, observation: Observation) -> float:
        """
        Update environment map with new observation.
        
        Returns:
            Novelty score of this observation
        """
        async with self._lock:
            # Get embedding if not provided
            if observation.embedding is None:
                observation.embedding = await self.embedding_provider.get_embedding(observation.state)

            # Compute novelty
            novelty = self.environment_map.get_novelty(observation.state, observation.embedding)

            # Add to map
            self.environment_map.add_observation(observation)

            # Check for discovery
            if novelty > self.min_novelty_threshold:
                self.discovery_count += 1
                if self.on_discovery:
                    if asyncio.iscoroutinefunction(self.on_discovery):
                        await self.on_discovery(observation, novelty)
                    else:
                        self.on_discovery(observation, novelty)

            return novelty

    def get_novelty(self, state: Dict[str, Any]) -> float:
        """Get novelty score for a state (sync)."""
        # Use hash embedding for speed
        obs = Observation(observation_id="", timestamp=0, state=state)
        return self.environment_map.get_novelty(state, obs.to_vector())

    def get_info_gain(self, state: Dict[str, Any]) -> float:
        """Get information gain for a state."""
        return self.environment_map.get_info_gain(state)

    def get_frontiers(self) -> List[Dict[str, Any]]:
        """Get current exploration frontiers."""
        return self.environment_map.frontiers

    def get_map_stats(self) -> Dict[str, Any]:
        """Get environment map statistics."""
        return {
            "regions_explored": len(self.environment_map.regions),
            "total_observations": len(self.environment_map.visited_states),
            "discoveries": self.discovery_count,
            "avg_visits_per_region": np.mean([
                r["count"] for r in self.environment_map.regions.values()
            ]) if self.environment_map.regions else 0,
            "frontier_count": len(self.environment_map.frontiers),
        }

    def set_strategy(self, strategy: ExplorationStrategy) -> None:
        """Change exploration strategy."""
        self.strategy = strategy

    def reset(self) -> None:
        """Reset explorer state."""
        self.environment_map = EnvironmentMap()
        self.action_history.clear()
        self.discovery_count = 0


# -------------------------------------------------------------------------
# Integration with Memory (P10)
# -------------------------------------------------------------------------

class MemoryIntegratedExplorer(CuriosityExplorer):
    """Explorer integrated with memory bank (P10)."""

    def __init__(
        self,
        memory_bank: Any,  # MemoryBank from memory_bank.py
        embedding_provider: Optional[EmbeddingProvider] = None,
        **kwargs,
    ):
        super().__init__(embedding_provider, **kwargs)
        self.memory_bank = memory_bank

    async def explore(
        self,
        state: Dict[str, Any],
        available_actions: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> ExplorationAction:
        # Enhance context with relevant memories
        if self.memory_bank and context:
            query = context.get("query", str(state))
            memories = self.memory_bank.search_all(query)
            context["relevant_memories"] = memories[:5]  # Top 5

        return await super().explore(state, available_actions, context)

    async def update_map(self, observation: Observation) -> float:
        novelty = await super().update_map(observation)

        # Store significant discoveries in memory
        if novelty > self.min_novelty_threshold * 2:
            self.memory_bank.memory.add_fact(
                key=f"discovery_{observation.observation_id}",
                content=f"Novel state discovered: {observation.state}",
                tags=["discovery", "exploration", f"novelty_{novelty:.2f}"],
            )

        return novelty


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_explorer(
    strategy: ExplorationStrategy = ExplorationStrategy.NOVELTY_SEARCH,
    embedding_type: str = "hash",
    **kwargs,
) -> CuriosityExplorer:
    """Create an explorer with specified configuration."""
    if embedding_type == "llm":
        provider = LLMaaSEmbeddingProvider()
    else:
        provider = HashEmbeddingProvider()

    return CuriosityExplorer(
        embedding_provider=provider,
        strategy=strategy,
        **kwargs,
    )


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Curiosity Explorer Demo")
        print("="*60)

        explorer = create_explorer(ExplorationStrategy.NOVELTY_SEARCH)

        # Simulate environment
        state = {"x": 0, "y": 0, "room": "start"}

        # Available actions
        actions = [
            {"type": "move", "params": {"dx": 1, "dy": 0}},
            {"type": "move", "params": {"dx": 0, "dy": 1}},
            {"type": "move", "params": {"dx": -1, "dy": 0}},
            {"type": "observe", "params": {"target": "surroundings"}},
        ]

        # Exploration loop
        for step in range(10):
            action = await explorer.explore(state, actions)
            print(f"Step {step}: {action.action_type} {action.parameters} "
                  f"(novelty={action.expected_novelty:.3f}, info_gain={action.expected_info_gain:.3f})")

            # Simulate state transition
            if action.action_type == "move":
                state["x"] += action.parameters.get("dx", 0)
                state["y"] += action.parameters.get("dy", 0)
            elif action.action_type == "observe":
                state.setdefault("observed", []).append(action.parameters.get("target"))

            # Update map with observation
            obs = Observation(
                observation_id=f"obs_{step}",
                timestamp=time.time(),
                state=state.copy(),
            )
            novelty = await explorer.update_map(obs)
            print(f"  Observed: {state} (novelty={novelty:.3f})")

        print(f"\nMap stats: {explorer.get_map_stats()}")
        print(f"Discoveries: {explorer.discovery_count}")

    asyncio.run(demo())
"""
Memory Package - Long-Term Memory & State Management for AI Swarm

Phase 10 Implementation:
- EpisodicMemory: Interaction history with semantic search and auto-summarization
- SemanticMemory: Structured knowledge graph with entities, relations, and hybrid queries
- ProceduralMemory: Learned skills with execution traces and success-rate weighting
- MemoryDecay: Time/access decay, deduplication, and conflict resolution
- Scratchpad: Cross-session state, checkpoints, working memory, task continuity
"""

from typing import (Any, Callable, Dict, List, Optional,  # perbaikan pre-existing
                    Sequence, Set, Tuple, Union)

from .episodic_memory import EpisodicMemory, EpisodicEvent
from .semantic_memory import SemanticMemory, Entity, Relation
from .procedural_memory import ProceduralMemory, Skill, ExecutionTrace
from .memory_decay import MemoryDecay, DecayConfig, MemoryItem
from .scratchpad import Scratchpad, Checkpoint, WorkingMemoryEntry, TaskContext

__version__ = "1.0.0"
__all__ = [
    # Episodic Memory
    "EpisodicMemory",
    "EpisodicEvent",

    # Semantic Memory
    "SemanticMemory",
    "Entity",
    "Relation",

    # Procedural Memory
    "ProceduralMemory",
    "Skill",
    "ExecutionTrace",

    # Memory Decay
    "MemoryDecay",
    "DecayConfig",
    "MemoryItem",

    # Scratchpad
    "Scratchpad",
    "Checkpoint",
    "WorkingMemoryEntry",
    "TaskContext",

    # Factory & Manager
    "create_memory_system",
    "MemoryManager",
]


def create_memory_system(
    base_path: str = "memory",
    embedding_model: str = "all-MiniLM-L6-v2"
) -> Dict[str, Any]:
    """
    Factory function to create a complete memory system with all components.

    Args:
        base_path: Base directory for memory databases
        embedding_model: Sentence transformer model for embeddings

    Returns:
        Dictionary with all memory components
    """
    from pathlib import Path
    Path(base_path).mkdir(parents=True, exist_ok=True)

    return {
        "episodic": EpisodicMemory(
            db_path=f"{base_path}/episodic.db",
            embedding_model=embedding_model
        ),
        "semantic": SemanticMemory(
            db_path=f"{base_path}/semantic.db",
            embedding_model=embedding_model
        ),
        "procedural": ProceduralMemory(
            db_path=f"{base_path}/procedural.db",
            embedding_model=embedding_model
        ),
        "decay": MemoryDecay(
            db_path=f"{base_path}/decay.db"
        ),
        "scratchpad": Scratchpad(
            db_path=f"{base_path}/scratchpad.db",
            jsonl_path=f"{base_path}/scratchpad.jsonl"
        )
    }


class MemoryManager:
    """
    High-level memory manager that coordinates all memory systems.
    Provides unified interface for storing and retrieving memories.
    """

    def __init__(
        self,
        base_path: str = "memory",
        embedding_model: str = "all-MiniLM-L6-v2",
        auto_decay_interval_hours: float = 24.0
    ):
        self.base_path = base_path
        self.embedding_model = embedding_model
        self.auto_decay_interval_hours = auto_decay_interval_hours
        self._last_decay = 0.0

        # Initialize all memory systems
        self.memory = create_memory_system(base_path, embedding_model)
        self.episodic = self.memory["episodic"]
        self.semantic = self.memory["semantic"]
        self.procedural = self.memory["procedural"]
        self.decay = self.memory["decay"]
        self.scratchpad = self.memory["scratchpad"]

    def store_interaction(
        self,
        session_id: str,
        user_message: str,
        assistant_response: str,
        metadata: Optional[Dict] = None,
        importance: float = 1.0
    ):
        """Store a conversation interaction across memory systems."""
        metadata = metadata or {}
        timestamp = time.time()

        # Store in episodic memory
        self.episodic.add_event(
            session_id=session_id,
            event_type="conversation",
            content=f"User: {user_message}\nAssistant: {assistant_response}",
            metadata=metadata,
            importance=importance,
            timestamp=timestamp
        )

        # Extract and store entities in semantic memory
        # (In practice, you'd use NER here)
        self._extract_and_store_entities(user_message + " " + assistant_response, session_id)

    def _extract_and_store_entities(self, text: str, session_id: str):
        """Extract entities from text and store in semantic memory."""
        # Simple keyword extraction (replace with proper NER in production)
        import re
        words = re.findall(r'\b[A-Z][a-z]+\b', text)
        for word in set(words):
            if len(word) > 2:
                self.semantic.add_entity(
                    canonical_name=word,
                    entity_type="concept",
                    description=f"Mentioned in session {session_id}",
                    source="extracted"
                )

    def store_skill(
        self,
        name: str,
        description: str,
        steps: List[Dict],
        skill_type: str = "workflow",
        session_id: Optional[str] = None
    ) -> Skill:
        """Store a learned skill."""
        skill = self.procedural.add_skill(
            name=name,
            description=description,
            skill_type=skill_type,
            steps=steps
        )

        # Also create checkpoint in scratchpad
        if session_id:
            self.scratchpad.create_checkpoint(
                name=f"skill_{name}",
                state={"skill_id": skill.id, "skill_name": name},
                session_id=session_id
            )

        return skill

    def record_skill_execution(
        self,
        skill_id: str,
        context: Dict,
        steps_executed: List[Dict],
        outputs: List,
        success: bool,
        reward: float = 0.0,
        execution_time: float = 0.0
    ) -> ExecutionTrace:
        """Record a skill execution."""
        return self.procedural.record_execution(
            skill_id=skill_id,
            context=context,
            steps_executed=steps_executed,
            outputs=outputs,
            success=success,
            reward=reward,
            execution_time=execution_time
        )

    def retrieve_relevant_memories(
        self,
        query: str,
        session_id: Optional[str] = None,
        top_k: int = 5
    ) -> Dict[str, List]:
        """Retrieve relevant memories from all systems."""
        results = {}

        # Episodic memories
        results["episodic"] = self.episodic.hybrid_search(
            query, session_id=session_id, top_k=top_k
        )

        # Semantic entities
        results["semantic"] = self.semantic.hybrid_search_entities(
            query, top_k=top_k
        )

        # Procedural skills
        results["procedural"] = self.procedural.semantic_search_skills(
            query, top_k=top_k
        )

        return results

    def get_skills_for_context(
        self,
        context: Dict,
        goal: str = "",
        available_tools: Optional[List[str]] = None,
        top_k: int = 3
    ) -> List[Tuple[Skill, float]]:
        """Get relevant skills for current context."""
        return self.procedural.retrieve_skills_for_context(
            context=context,
            current_goal=goal,
            available_tools=available_tools,
            top_k=top_k
        )

    def apply_decay(self):
        """Apply memory decay if interval has passed."""
        now = time.time()
        hours_since = (now - self._last_decay) / 3600

        if hours_since >= self.auto_decay_interval_hours:
            self.decay.apply_combined_decay(hours_elapsed=hours_since)
            self._last_decay = now

    def create_session_checkpoint(
        self,
        session_id: str,
        name: str,
        state: Dict,
        variables: Optional[Dict] = None
    ) -> Checkpoint:
        """Create a session checkpoint."""
        return self.scratchpad.create_checkpoint(
            session_id=session_id,
            name=name,
            state=state,
            variables=variables or {}
        )

    def save_task_progress(
        self,
        task_id: str,
        state: Dict,
        variables: Dict,
        current_step: int,
        intermediate_result: Optional[Dict] = None
    ):
        """Save task progress."""
        self.scratchpad.update_task(
            task_id=task_id,
            state=state,
            variables=variables,
            current_step=current_step,
            intermediate_result=intermediate_result
        )

    def get_session_summary(self, session_id: str) -> Optional[str]:
        """Get session summary from episodic memory."""
        return self.episodic.get_session_summary(session_id)

    def export_all(self, output_dir: str):
        """Export all memory systems."""
        from pathlib import Path
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        self.episodic.export_session("all", f"{output_dir}/episodic.json")
        self.semantic.export_graph(f"{output_dir}/semantic.json")
        self.procedural.export_skills(f"{output_dir}/procedural.json")
        self.scratchpad.export_session("default", f"{output_dir}/scratchpad.json")

    def get_stats(self) -> Dict[str, Any]:
        """Get combined statistics."""
        return {
            "episodic": self.episodic.get_session_stats("default") if hasattr(self.episodic, 'get_session_stats') else {},
            "semantic": self.semantic.get_stats(),
            "procedural": self.procedural.get_stats(),
            "decay": self.decay.get_decay_stats(),
            "scratchpad": self.scratchpad.get_stats()
        }

    def close(self):
        """Close all memory systems."""
        for system in self.memory.values():
            system.close()


# Import time for factory function
import time
from typing import Optional, Dict, Any, List, Tuple
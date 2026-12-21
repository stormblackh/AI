"""
P5-T4: Speculative Execution - Predictive Tool Pre-fetching

Predicts next tools from context and pre-fetches/executes speculatively.
Commits or discards results based on actual execution path.
"""

import asyncio
import logging
import time
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import deque
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SpeculationStatus(Enum):
    """Status of a speculation"""
    PREDICTED = "predicted"
    PREFETCHING = "prefetching"
    EXECUTING = "executing"
    COMPLETED = "completed"
    COMMITTED = "committed"
    DISCARDED = "discarded"
    FAILED = "failed"


@dataclass
class Speculation:
    """A speculative execution"""
    id: str
    predicted_tool: str
    predicted_args: Dict[str, Any]
    confidence: float
    status: SpeculationStatus = SpeculationStatus.PREDICTED
    result: Any = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    committed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionContext:
    """Context for predicting next actions"""
    conversation_history: List[Dict[str, Any]]
    available_tools: List[Dict[str, Any]]
    current_task: str
    user_intent: Optional[str] = None
    domain: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolPredictor:
    """Predicts next tool calls from context"""

    def __init__(self):
        # Pattern database: (previous_tools) -> (next_tool, probability)
        self.patterns: Dict[Tuple[str, ...], List[Tuple[str, float]]] = {}
        # Tool co-occurrence matrix
        self.co_occurrence: Dict[str, Dict[str, float]] = {}
        # Domain-specific patterns
        self.domain_patterns: Dict[str, Dict[Tuple[str, ...], List[Tuple[str, float]]]] = {}

    def learn_from_trace(self, tool_sequence: List[str], domain: Optional[str] = None):
        """Learn patterns from execution trace"""
        for i in range(len(tool_sequence) - 1):
            prev = tuple(tool_sequence[max(0, i-2):i+1])  # 3-gram
            next_tool = tool_sequence[i+1]

            # Global patterns
            if prev not in self.patterns:
                self.patterns[prev] = []
            self._update_pattern_list(self.patterns[prev], next_tool)

            # Domain-specific
            if domain:
                if domain not in self.domain_patterns:
                    self.domain_patterns[domain] = {}
                if prev not in self.domain_patterns[domain]:
                    self.domain_patterns[domain][prev] = []
                self._update_pattern_list(self.domain_patterns[domain][prev], next_tool)

            # Co-occurrence
            for t in tool_sequence[:i+1]:
                if t not in self.co_occurrence:
                    self.co_occurrence[t] = {}
                self.co_occurrence[t][next_tool] = self.co_occurrence[t].get(next_tool, 0) + 1

    def _update_pattern_list(self, pattern_list: List[Tuple[str, float]], tool: str):
        """Update pattern list with new occurrence"""
        for i, (t, count) in enumerate(pattern_list):
            if t == tool:
                pattern_list[i] = (t, count + 1)
                return
        pattern_list.append((tool, 1))

    def predict(
        self,
        context: ExecutionContext,
        top_k: int = 3,
        min_confidence: float = 0.3,
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        """
        Predict next tool calls.

        Returns:
            List of (tool_name, predicted_args, confidence)
        """
        predictions = []

        # Get recent tool history
        recent_tools = self._extract_recent_tools(context.conversation_history)

        # Try exact pattern match (3-gram -> 2-gram -> 1-gram)
        for n in [3, 2, 1]:
            if len(recent_tools) >= n:
                key = tuple(recent_tools[-n:])
                patterns = self.patterns.get(key, [])

                # Also check domain-specific
                if context.domain and context.domain in self.domain_patterns:
                    patterns += self.domain_patterns[context.domain].get(key, [])

                if patterns:
                    total = sum(c for _, c in patterns)
                    for tool, count in patterns:
                        conf = count / total
                        if conf >= min_confidence:
                            args = self._predict_args(tool, context)
                            predictions.append((tool, args, conf))

        # If no pattern match, use co-occurrence
        if not predictions and recent_tools:
            last_tool = recent_tools[-1]
            co_occur = self.co_occurrence.get(last_tool, {})
            if co_occur:
                total = sum(co_occur.values())
                for tool, count in sorted(co_occur.items(), key=lambda x: -x[1])[:top_k]:
                    conf = count / total * 0.5  # Lower confidence for co-occurrence
                    if conf >= min_confidence:
                        args = self._predict_args(tool, context)
                        predictions.append((tool, args, conf))

        # Sort by confidence
        predictions.sort(key=lambda x: -x[2])
        return predictions[:top_k]

    def _extract_recent_tools(self, history: List[Dict[str, Any]]) -> List[str]:
        """Extract tool names from conversation history"""
        tools = []
        for msg in reversed(history[-10:]):  # Last 10 messages
            if msg.get("role") == "tool" or msg.get("type") == "tool_call":
                tool_name = msg.get("name") or msg.get("tool")
                if tool_name:
                    tools.append(tool_name)
            elif "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    tools.append(tc.get("function", {}).get("name", ""))
        return list(reversed(tools))

    def _predict_args(self, tool: str, context: ExecutionContext) -> Dict[str, Any]:
        """Predict arguments for a tool (simplified)"""
        # In production, this would use more sophisticated prediction
        # For now, return empty args - actual args would come from LLM
        return {}


class SpeculativeExecutor:
    """
    Executes tool calls speculatively based on predictions.

    Flow:
    1. Predict next tools from context
    2. Pre-fetch/pre-execute top predictions
    3. When actual tool call arrives, commit matching speculation or discard
    """

    def __init__(
        self,
        predictor: Optional[ToolPredictor] = None,
        max_speculations: int = 5,
        max_concurrent: int = 3,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        cache_ttl: float = 30.0,  # seconds
        enable_prefetch: bool = True,
        enable_preexecute: bool = True,
    ):
        self.predictor = predictor or ToolPredictor()
        self.max_speculations = max_speculations
        self.max_concurrent = max_concurrent
        self.tool_executor = tool_executor
        self.cache_ttl = cache_ttl
        self.enable_prefetch = enable_prefetch
        self.enable_preexecute = enable_preexecute

        self.speculations: Dict[str, Speculation] = {}
        self.speculation_queue: asyncio.Queue = asyncio.Queue()
        self.results_cache: Dict[str, Tuple[Any, float]] = {}  # (result, timestamp)
        self.running = False
        self.worker_task: Optional[asyncio.Task] = None
        self.semaphore = asyncio.Semaphore(max_concurrent)

        # Stats
        self.stats = {
            "predictions_made": 0,
            "speculations_started": 0,
            "speculations_committed": 0,
            "speculations_discarded": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    async def start(self):
        """Start the speculation worker"""
        if self.running:
            return
        self.running = True
        self.worker_task = asyncio.create_task(self._worker())
        logger.info("Speculative executor started")

    async def stop(self):
        """Stop the speculation worker"""
        self.running = False
        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
        logger.info("Speculative executor stopped")

    def update_context(self, context: ExecutionContext):
        """Update context and trigger new predictions"""
        predictions = self.predictor.predict(context)

        for tool, args, confidence in predictions:
            if confidence < 0.3:
                continue

            # Create speculation
            spec_id = self._generate_spec_id(tool, args)
            if spec_id in self.speculations:
                continue

            speculation = Speculation(
                id=spec_id,
                predicted_tool=tool,
                predicted_args=args,
                confidence=confidence,
            )
            self.speculations[spec_id] = speculation
            self.stats["predictions_made"] += 1

            # Queue for prefetch/execution
            if self.enable_prefetch or self.enable_preexecute:
                self.speculation_queue.put_nowait(speculation)

    async def execute_tool(self, tool: str, args: Dict[str, Any]) -> Any:
        """
        Execute a tool, using speculation if available.

        Returns:
            Tool result (from cache if speculated, or fresh execution)
        """
        spec_id = self._generate_spec_id(tool, args)

        # Check if we have a completed speculation
        if spec_id in self.speculations:
            spec = self.speculations[spec_id]
            if spec.status == SpeculationStatus.COMPLETED:
                # Commit the speculation
                spec.status = SpeculationStatus.COMMITTED
                spec.committed_at = time.time()
                self.stats["speculations_committed"] += 1
                logger.info(f"Committed speculation {spec_id} for {tool}")
                return spec.result

            elif spec.status in (SpeculationStatus.EXECUTING, SpeculationStatus.PREFETCHING):
                # Wait for completion
                spec.status = SpeculationStatus.COMMITTED
                while spec.status != SpeculationStatus.COMPLETED:
                    await asyncio.sleep(0.01)
                spec.committed_at = time.time()
                self.stats["speculations_committed"] += 1
                return spec.result

        # No speculation or not ready - execute normally
        self.stats["cache_misses"] += 1
        if self.tool_executor:
            result = await self.tool_executor(tool, args)
        else:
            result = {"error": "No tool executor configured"}

        # Cache result
        self._cache_result(spec_id, result)
        return result

    def _generate_spec_id(self, tool: str, args: Dict[str, Any]) -> str:
        """Generate deterministic ID for speculation"""
        content = f"{tool}:{json.dumps(args, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def _cache_result(self, spec_id: str, result: Any):
        """Cache a result with timestamp"""
        self.results_cache[spec_id] = (result, time.time())
        # Clean old entries
        self._cleanup_cache()

    def _cleanup_cache(self):
        """Remove expired cache entries"""
        now = time.time()
        expired = [k for k, (_, ts) in self.results_cache.items() if now - ts > self.cache_ttl]
        for k in expired:
            del self.results_cache[k]

    async def _worker(self):
        """Background worker that processes speculation queue"""
        while self.running:
            try:
                speculation = await asyncio.wait_for(
                    self.speculation_queue.get(),
                    timeout=1.0
                )
                await self._process_speculation(speculation)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Speculation worker error: {e}")

    async def _process_speculation(self, speculation: Speculation):
        """Process a single speculation"""
        async with self.semaphore:
            # Check if already completed or discarded
            if speculation.status in (SpeculationStatus.COMPLETED, SpeculationStatus.DISCARDED, SpeculationStatus.COMMITTED):
                return

            # Check cache first
            if speculation.id in self.results_cache:
                speculation.result, _ = self.results_cache[speculation.id]
                speculation.status = SpeculationStatus.COMPLETED
                speculation.completed_at = time.time()
                self.stats["cache_hits"] += 1
                return

            # Prefetch: prepare but don't execute
            if self.enable_prefetch and not self.enable_preexecute:
                speculation.status = SpeculationStatus.PREFETCHING
                # In real implementation, this might pre-load data, warm connections, etc.
                speculation.status = SpeculationStatus.COMPLETED
                speculation.completed_at = time.time()
                return

            # Pre-execute: actually run the tool
            if self.enable_preexecute and self.tool_executor:
                speculation.status = SpeculationStatus.EXECUTING
                speculation.started_at = time.time()
                self.stats["speculations_started"] += 1

                try:
                    result = await self.tool_executor(speculation.predicted_tool, speculation.predicted_args)
                    speculation.result = result
                    speculation.status = SpeculationStatus.COMPLETED
                    speculation.completed_at = time.time()
                    self._cache_result(speculation.id, result)
                except Exception as e:
                    speculation.error = str(e)
                    speculation.status = SpeculationStatus.FAILED
                    speculation.completed_at = time.time()
                    logger.warning(f"Speculation {speculation.id} failed: {e}")

    def discard_speculation(self, tool: str, args: Dict[str, Any]):
        """Explicitly discard a speculation"""
        spec_id = self._generate_spec_id(tool, args)
        if spec_id in self.speculations:
            self.speculations[spec_id].status = SpeculationStatus.DISCARDED
            self.stats["speculations_discarded"] += 1

    def discard_all_uncommitted(self):
        """Discard all uncommitted speculations"""
        for spec in self.speculations.values():
            if spec.status not in (SpeculationStatus.COMMITTED, SpeculationStatus.DISCARDED):
                spec.status = SpeculationStatus.DISCARDED
                self.stats["speculations_discarded"] += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get execution statistics"""
        total = self.stats["speculations_committed"] + self.stats["speculations_discarded"]
        hit_rate = self.stats["speculations_committed"] / total if total > 0 else 0

        return {
            **self.stats,
            "active_speculations": len([
                s for s in self.speculations.values()
                if s.status not in (SpeculationStatus.COMMITTED, SpeculationStatus.DISCARDED)
            ]),
            "cache_size": len(self.results_cache),
            "commit_rate": hit_rate,
        }

    def get_pending_speculations(self) -> List[Speculation]:
        """Get all pending speculations"""
        return [
            s for s in self.speculations.values()
            if s.status in (SpeculationStatus.PREDICTED, SpeculationStatus.PREFETCHING, SpeculationStatus.EXECUTING)
        ]


class AdaptiveSpeculativeExecutor(SpeculativeExecutor):
    """
    Adaptive speculative executor that learns from commit/discard patterns
    to improve prediction accuracy.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tool_accuracy: Dict[str, Dict[str, float]] = {}  # tool -> {committed, discarded}
        self.context_patterns: Dict[str, List[str]] = {}  # context_hash -> committed_tools

    def update_context(self, context: ExecutionContext):
        """Update context with adaptive learning"""
        # Get base predictions
        predictions = self.predictor.predict(context)

        # Adjust confidence based on learned accuracy
        adjusted = []
        for tool, args, conf in predictions:
            accuracy = self._get_tool_accuracy(tool)
            adjusted_conf = conf * accuracy
            adjusted.append((tool, args, adjusted_conf))

        # Create speculations with adjusted confidence
        for tool, args, confidence in adjusted:
            if confidence < 0.2:  # Lower threshold due to adjustment
                continue

            spec_id = self._generate_spec_id(tool, args)
            if spec_id in self.speculations:
                continue

            speculation = Speculation(
                id=spec_id,
                predicted_tool=tool,
                predicted_args=args,
                confidence=confidence,
            )
            self.speculations[spec_id] = speculation
            self.stats["predictions_made"] += 1

            if self.enable_prefetch or self.enable_preexecute:
                self.speculation_queue.put_nowait(speculation)

    def _get_tool_accuracy(self, tool: str) -> float:
        """Get learned accuracy for a tool"""
        if tool not in self.tool_accuracy:
            return 1.0  # Default optimistic

        stats = self.tool_accuracy[tool]
        total = stats.get("committed", 0) + stats.get("discarded", 0)
        if total < 5:
            return 1.0  # Not enough data

        return stats.get("committed", 0) / total

    def _record_commit(self, tool: str):
        """Record a committed speculation"""
        if tool not in self.tool_accuracy:
            self.tool_accuracy[tool] = {"committed": 0, "discarded": 0}
        self.tool_accuracy[tool]["committed"] += 1

    def _record_discard(self, tool: str):
        """Record a discarded speculation"""
        if tool not in self.tool_accuracy:
            self.tool_accuracy[tool] = {"committed": 0, "discarded": 0}
        self.tool_accuracy[tool]["discarded"] += 1

    async def execute_tool(self, tool: str, args: Dict[str, Any]) -> Any:
        result = await super().execute_tool(tool, args)
        spec_id = self._generate_spec_id(tool, args)

        if spec_id in self.speculations:
            spec = self.speculations[spec_id]
            if spec.status == SpeculationStatus.COMMITTED:
                self._record_commit(tool)
            elif spec.status == SpeculationStatus.DISCARDED:
                self._record_discard(tool)

        return result

    def get_adaptive_stats(self) -> Dict[str, Any]:
        """Get adaptive learning statistics"""
        base_stats = self.get_stats()
        base_stats["tool_accuracy"] = {
            tool: {
                "accuracy": stats.get("committed", 0) / max(1, stats.get("committed", 0) + stats.get("discarded", 0)),
                "committed": stats.get("committed", 0),
                "discarded": stats.get("discarded", 0),
            }
            for tool, stats in self.tool_accuracy.items()
        }
        return base_stats
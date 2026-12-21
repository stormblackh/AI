"""
P5-T3: Map-Reduce Pattern - Parallel Partition Processing

Implements distributed map-reduce for LLM workloads:
- Partition input into chunks
- Process partitions in parallel with semaphore-controlled concurrency
- Aggregate results with custom reducers
- Progress tracking and error handling per partition
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, TypeVar, Generic
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

T = TypeVar('T')
R = TypeVar('R')


class PartitionStatus(Enum):
    """Status of a partition"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Partition(Generic[T]):
    """A single partition of input data"""
    id: str
    data: T
    index: int
    total: int
    status: PartitionStatus = PartitionStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MapResult(Generic[R]):
    """Result of map phase"""
    partition_id: str
    index: int
    output: R
    latency_ms: float
    tokens_used: int = 0
    cost: float = 0.0


@dataclass
class ReduceResult(Generic[R]):
    """Result of reduce phase"""
    final_output: R
    partition_results: List[MapResult[R]]
    total_latency_ms: float
    total_tokens: int
    total_cost: float
    failed_partitions: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


class Partitioner(Generic[T]):
    """Base class for partitioning strategies"""

    def partition(self, data: T, num_partitions: int) -> List[Partition[T]]:
        """Partition data into N partitions"""
        raise NotImplementedError


class ListPartitioner(Partitioner[List[Any]]):
    """Partition a list into roughly equal chunks"""

    def partition(self, data: List[Any], num_partitions: int) -> List[Partition[List[Any]]]:
        if not data:
            return []

        chunk_size = max(1, len(data) // num_partitions)
        partitions = []

        for i in range(0, len(data), chunk_size):
            chunk = data[i:i + chunk_size]
            partitions.append(Partition(
                id=str(uuid.uuid4())[:8],
                data=chunk,
                index=len(partitions),
                total=0,  # Will be set after
            ))

        # Update totals
        for p in partitions:
            p.total = len(partitions)

        return partitions


class TextPartitioner(Partitioner[str]):
    """Partition text by tokens/characters with overlap"""

    def __init__(self, max_chunk_size: int = 4000, overlap: int = 200):
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap

    def partition(self, data: str, num_partitions: int) -> List[Partition[str]]:
        if not data:
            return []

        # Estimate partitions needed
        estimated_partitions = max(1, len(data) // self.max_chunk_size)
        num_partitions = min(num_partitions, estimated_partitions)

        # Split by paragraphs first
        paragraphs = data.split('\n\n')
        partitions = []
        current_chunk = ""
        current_tokens = 0

        for para in paragraphs:
            para_tokens = len(para.split()) * 1.3  # Rough token estimate

            if current_tokens + para_tokens > self.max_chunk_size and current_chunk:
                partitions.append(Partition(
                    id=str(uuid.uuid4())[:8],
                    data=current_chunk.strip(),
                    index=len(partitions),
                    total=0,
                ))
                # Start new chunk with overlap
                overlap_text = current_chunk[-self.overlap:] if len(current_chunk) > self.overlap else current_chunk
                current_chunk = overlap_text + "\n\n" + para
                current_tokens = len(current_chunk.split()) * 1.3
            else:
                current_chunk += "\n\n" + para if current_chunk else para
                current_tokens += para_tokens

        if current_chunk:
            partitions.append(Partition(
                id=str(uuid.uuid4())[:8],
                data=current_chunk.strip(),
                index=len(partitions),
                total=0,
            ))

        # Update totals
        for p in partitions:
            p.total = len(partitions)

        return partitions


class ProgressTracker:
    """Tracks and reports progress of map-reduce execution"""

    def __init__(self, total_partitions: int, callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.total = total_partitions
        self.completed = 0
        self.failed = 0
        self.processing = 0
        self.callback = callback
        self.start_time = time.time()
        self.partition_times: Dict[str, float] = {}

    def on_start(self, partition_id: str):
        self.processing += 1
        self.partition_times[partition_id] = time.time()
        self._report()

    def on_complete(self, partition_id: str, success: bool = True):
        self.processing -= 1
        if success:
            self.completed += 1
        else:
            self.failed += 1
        self._report()

    def _report(self):
        if self.callback:
            elapsed = time.time() - self.start_time
            avg_time = elapsed / max(self.completed, 1) if self.completed > 0 else 0
            remaining = self.total - self.completed - self.failed
            eta = avg_time * remaining if remaining > 0 else 0

            self.callback({
                "total": self.total,
                "completed": self.completed,
                "failed": self.failed,
                "processing": self.processing,
                "pending": self.total - self.completed - self.failed - self.processing,
                "progress_pct": (self.completed / self.total * 100) if self.total > 0 else 0,
                "elapsed_sec": elapsed,
                "eta_sec": eta,
                "throughput": self.completed / elapsed if elapsed > 0 else 0,
            })

    def get_summary(self) -> Dict[str, Any]:
        elapsed = time.time() - self.start_time
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "success_rate": self.completed / self.total if self.total > 0 else 0,
            "total_time_sec": elapsed,
            "avg_time_per_partition": elapsed / max(self.completed, 1) if self.completed > 0 else 0,
        }


class MapReduce(Generic[T, R]):
    """
    Map-Reduce executor for parallel LLM processing.

    Usage:
        mr = MapReduce(
            map_func=async_map_function,
            reduce_func=reduce_function,
            max_concurrent=5,
        )
        result = await mr.execute(data, num_partitions=10)
    """

    def __init__(
        self,
        map_func: Callable[[Partition[T]], AsyncGenerator[R, None] | R],
        reduce_func: Callable[[List[MapResult[R]]], R],
        max_concurrent: int = 5,
        partitioner: Optional[Partitioner[T]] = None,
        error_handler: Optional[Callable[[Partition[T], Exception], Optional[R]]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        timeout_per_partition: Optional[float] = None,
        retry_failed: bool = True,
        max_retries: int = 2,
    ):
        """
        Initialize MapReduce executor.

        Args:
            map_func: Async function(partition) -> result (can be async generator for streaming)
            reduce_func: Function(list_of_map_results) -> final_result
            max_concurrent: Maximum concurrent partitions (semaphore)
            partitioner: Custom partitioner (default: ListPartitioner or TextPartitioner)
            error_handler: Function(partition, exception) -> optional fallback result
            progress_callback: Function(progress_dict) for progress updates
            timeout_per_partition: Max seconds per partition
            retry_failed: Whether to retry failed partitions
            max_retries: Max retry attempts
        """
        self.map_func = map_func
        self.reduce_func = reduce_func
        self.max_concurrent = max_concurrent
        self.partitioner = partitioner
        self.error_handler = error_handler
        self.progress_callback = progress_callback
        self.timeout_per_partition = timeout_per_partition
        self.retry_failed = retry_failed
        self.max_retries = max_retries

        self.semaphore: Optional[asyncio.Semaphore] = None
        self.tracker: Optional[ProgressTracker] = None

    async def execute(
        self,
        data: T,
        num_partitions: Optional[int] = None,
        custom_partitioner: Optional[Partitioner[T]] = None,
    ) -> ReduceResult[R]:
        """
        Execute map-reduce on input data.

        Args:
            data: Input data to process
            num_partitions: Number of partitions (auto if None)
            custom_partitioner: Override partitioner for this execution

        Returns:
            ReduceResult with final output and metadata
        """
        start_time = time.time()

        # Determine partitioner
        partitioner = custom_partitioner or self.partitioner
        if partitioner is None:
            if isinstance(data, list):
                partitioner = ListPartitioner()
            elif isinstance(data, str):
                partitioner = TextPartitioner()
            else:
                raise ValueError("No partitioner provided and cannot infer from data type")

        # Determine number of partitions
        if num_partitions is None:
            num_partitions = self.max_concurrent * 2  # Default heuristic

        # Create partitions
        partitions = partitioner.partition(data, num_partitions)
        logger.info(f"Created {len(partitions)} partitions")

        # Initialize progress tracking
        self.tracker = ProgressTracker(len(partitions), self.progress_callback)
        self.semaphore = asyncio.Semaphore(self.max_concurrent)

        # Process partitions
        map_results = await self._process_partitions(partitions)

        # Reduce
        reduce_start = time.time()
        final_output = self.reduce_func(map_results)
        reduce_latency = (time.time() - reduce_start) * 1000

        # Collect stats
        total_latency = (time.time() - start_time) * 1000
        total_tokens = sum(r.tokens_used for r in map_results)
        total_cost = sum(r.cost for r in map_results)
        failed = [r.partition_id for r in map_results if r.output is None]

        return ReduceResult(
            final_output=final_output,
            partition_results=map_results,
            total_latency_ms=total_latency,
            total_tokens=total_tokens,
            total_cost=total_cost,
            failed_partitions=failed,
            metadata={
                "num_partitions": len(partitions),
                "max_concurrent": self.max_concurrent,
                "reduce_latency_ms": reduce_latency,
                "tracker_summary": self.tracker.get_summary() if self.tracker else {},
            }
        )

    async def _process_partitions(self, partitions: List[Partition[T]]) -> List[MapResult[R]]:
        """Process all partitions with concurrency control"""
        # Create tasks for all partitions
        tasks = [
            self._process_partition(p)
            for p in partitions
        ]

        # Execute with gather (semaphore limits concurrency inside _process_partition)
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        map_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Partition {partitions[i].id} failed with exception: {result}")
                map_results.append(MapResult(
                    partition_id=partitions[i].id,
                    index=partitions[i].index,
                    output=None,
                    latency_ms=0,
                    tokens_used=0,
                    cost=0.0,
                ))
            else:
                map_results.append(result)

        return map_results

    async def _process_partition(self, partition: Partition[T]) -> MapResult[R]:
        """Process a single partition with retries and timeout"""
        async with self.semaphore:
            self.tracker.on_start(partition.id)
            partition.status = PartitionStatus.PROCESSING
            partition.start_time = time.time()

            last_error = None

            for attempt in range(self.max_retries + 1):
                try:
                    # Execute with timeout
                    if self.timeout_per_partition:
                        result = await asyncio.wait_for(
                            self._execute_map(partition),
                            timeout=self.timeout_per_partition
                        )
                    else:
                        result = await self._execute_map(partition)

                    partition.status = PartitionStatus.COMPLETED
                    partition.result = result.output
                    partition.end_time = time.time()
                    self.tracker.on_complete(partition.id, success=True)
                    return result

                except asyncio.TimeoutError:
                    last_error = f"Timeout after {self.timeout_per_partition}s"
                    logger.warning(f"Partition {partition.id} attempt {attempt + 1} timed out")
                except Exception as e:
                    last_error = str(e)
                    logger.warning(f"Partition {partition.id} attempt {attempt + 1} failed: {e}")

                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))  # Exponential backoff

            # All retries exhausted
            partition.status = PartitionStatus.FAILED
            partition.error = last_error
            partition.end_time = time.time()

            # Try error handler
            fallback = None
            if self.error_handler:
                try:
                    fallback = self.error_handler(partition, Exception(last_error or "Unknown error"))
                except Exception as e:
                    logger.error(f"Error handler failed for {partition.id}: {e}")

            self.tracker.on_complete(partition.id, success=False)

            return MapResult(
                partition_id=partition.id,
                index=partition.index,
                output=fallback,
                latency_ms=(partition.end_time - partition.start_time) * 1000 if partition.start_time else 0,
                tokens_used=0,
                cost=0.0,
            )

    async def _execute_map(self, partition: Partition[T]) -> MapResult[R]:
        """Execute map function on partition"""
        map_start = time.time()

        # Call map function
        result = self.map_func(partition)

        # Handle async generator
        if hasattr(result, '__aiter__'):
            # Async generator - collect all values
            outputs = []
            async for item in result:
                outputs.append(item)
            output = outputs[-1] if outputs else None  # Use last value
        else:
            # Regular async function or sync function
            if asyncio.iscoroutine(result):
                output = await result
            else:
                output = result

        latency = (time.time() - map_start) * 1000

        return MapResult(
            partition_id=partition.id,
            index=partition.index,
            output=output,
            latency_ms=latency,
            tokens_used=0,  # Would be filled by actual LLM call
            cost=0.0,
        )

    def execute_sync(
        self,
        data: T,
        num_partitions: Optional[int] = None,
        custom_partitioner: Optional[Partitioner[T]] = None,
    ) -> ReduceResult[R]:
        """Synchronous wrapper"""
        return asyncio.run(self.execute(data, num_partitions, custom_partitioner))


# Convenience functions for common patterns

async def map_reduce_summarize(
    texts: List[str],
    summarizer: Callable[[str], Any],
    max_concurrent: int = 5,
    final_reducer: Optional[Callable[[List[str]], str]] = None,
) -> str:
    """Map-reduce for document summarization"""
    def default_reduce(summaries: List[MapResult[str]]) -> str:
        valid = [s.output for s in summaries if s.output]
        return "\n\n".join(valid)

    mr = MapReduce(
        map_func=lambda p: summarizer("\n".join(p.data)),
        reduce_func=final_reduce or default_reduce,
        max_concurrent=max_concurrent,
        partitioner=ListPartitioner(),
    )

    result = await mr.execute(texts)
    return result.final_output


async def map_reduce_extract(
    documents: List[str],
    extractor: Callable[[str], Any],
    max_concurrent: int = 5,
    aggregator: Optional[Callable[[List[Any]], Any]] = None,
) -> Any:
    """Map-reduce for information extraction"""
    def default_aggregate(extractions: List[MapResult[Any]]) -> List[Any]:
        return [e.output for e in extractions if e.output is not None]

    mr = MapReduce(
        map_func=lambda p: extractor(p.data),
        reduce_func=aggregator or default_aggregate,
        max_concurrent=max_concurrent,
        partitioner=ListPartitioner(),
    )

    result = await mr.execute(documents)
    return result.final_output


# Streaming map-reduce for real-time results
class StreamingMapReduce(Generic[T, R]):
    """Map-reduce that yields results as they complete"""

    def __init__(self, map_reduce: MapReduce[T, R]):
        self.map_reduce = map_reduce
        self._results: List[MapResult[R]] = []
        self._completed = 0

    async def execute_streaming(
        self,
        data: T,
        num_partitions: Optional[int] = None,
    ) -> AsyncGenerator[MapResult[R], None]:
        """Execute and yield results as they complete"""
        partitioner = self.map_reduce.partitioner
        if partitioner is None:
            if isinstance(data, list):
                partitioner = ListPartitioner()
            elif isinstance(data, str):
                partitioner = TextPartitioner()
            else:
                raise ValueError("No partitioner available")

        if num_partitions is None:
            num_partitions = self.map_reduce.max_concurrent * 2

        partitions = partitioner.partition(data, num_partitions)
        self.map_reduce.tracker = ProgressTracker(len(partitions))
        self.map_reduce.semaphore = asyncio.Semaphore(self.map_reduce.max_concurrent)

        # Create tasks
        tasks = {
            asyncio.create_task(self.map_reduce._process_partition(p)): p
            for p in partitions
        }

        # Yield as they complete
        while tasks:
            done, pending = await asyncio.wait(
                tasks.keys(),
                return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                partition = tasks.pop(task)
                try:
                    result = await task
                    self._results.append(result)
                    yield result
                except Exception as e:
                    logger.error(f"Streaming partition {partition.id} failed: {e}")
                    yield MapResult(
                        partition_id=partition.id,
                        index=partition.index,
                        output=None,
                        latency_ms=0,
                        tokens_used=0,
                        cost=0.0,
                    )

        # Final reduce (optional, not yielded)
        if self._results:
            self.map_reduce.reduce_func(self._results)
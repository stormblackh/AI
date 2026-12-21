"""
P4-T13: Unified RAG Pipeline Orchestration

Provides a complete, configurable RAG pipeline with stages:
1. Ingest - Load and chunk documents
2. Index - Create embeddings and indexes
3. Retrieve - Multi-strategy retrieval
4. Rerank - Cross-encoder reranking
5. Generate - LLM generation with citations
6. Verify - Answer verification and quality check

Features:
- Configurable per-stage components
- Metrics and observability
- Pipeline serialization
- Async and batch processing
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class PipelineStage(Enum):
    """Pipeline stages."""

    INGEST = "ingest"
    INDEX = "index"
    RETRIEVE = "retrieve"
    RERANK = "rerank"
    GENERATE = "generate"
    VERIFY = "verify"


class RetrievalStrategy(Enum):
    """Retrieval strategies."""

    HYBRID = "hybrid"
    VECTOR = "vector"
    BM25 = "bm25"
    GRAPH = "graph"
    PARENT_DOCUMENT = "parent_document"
    CONTEXTUAL = "contextual"
    LATE_CHUNKING = "late_chunking"
    MULTI_QUERY = "multi_query"


@dataclass
class PipelineConfig:
    """Configuration for RAGPipeline."""

    # Stage enablement
    enable_ingest: bool = True
    enable_index: bool = True
    enable_retrieve: bool = True
    enable_rerank: bool = True
    enable_generate: bool = True
    enable_verify: bool = False

    # Ingest settings
    chunker: Any = None  # ASTChunker or similar
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Index settings
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = "cpu"
    index_type: str = "hybrid"  # hybrid, vector, bm25, graph

    # Retrieve settings
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    retrieve_top_k: int = 20
    multi_query_config: Any = None  # MultiQueryConfig
    metadata_filter_config: Any = None  # MetadataFilterConfig

    # Rerank settings
    reranker: Any = None  # CrossEncoderRerank
    rerank_top_k: int = 5
    rerank_model: str = "BAAI/bge-reranker-base"

    # Generate settings
    generator: Any = None  # LLM generator
    generator_model: str = "gpt-4o-mini"
    generator_temperature: float = 0.1
    generator_max_tokens: int = 1024
    citation_style: str = "numeric"
    context_compression_config: Any = None  # CompressionConfig
    prompt_cache_config: Any = None  # PromptCacheConfig

    # Verify settings
    verifier: Any = None  # Answer verifier
    verify_threshold: float = 0.7

    # Pipeline behavior
    max_context_tokens: int = 8000
    enable_streaming: bool = False
    batch_size: int = 32

    # Observability
    enable_metrics: bool = True
    metrics_callback: Callable[[dict[str, Any]], None] | None = None
    log_level: str = "INFO"


@dataclass
class PipelineMetrics:
    """Pipeline execution metrics."""

    pipeline_id: str
    query: str
    start_time: float
    end_time: float | None = None

    # Stage timings (seconds)
    stage_timings: dict[str, float] = field(default_factory=dict)

    # Stage results
    num_documents_ingested: int = 0
    num_chunks_indexed: int = 0
    num_retrieved: int = 0
    num_reranked: int = 0
    num_generated_tokens: int = 0
    verification_score: float = 0.0

    # Cache stats
    cache_hits: int = 0
    cache_misses: int = 0

    # Errors
    errors: list[str] = field(default_factory=list)

    @property
    def total_time(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "query": self.query,
            "total_time": self.total_time,
            "stage_timings": self.stage_timings,
            "num_documents_ingested": self.num_documents_ingested,
            "num_chunks_indexed": self.num_chunks_indexed,
            "num_retrieved": self.num_retrieved,
            "num_reranked": self.num_reranked,
            "num_generated_tokens": self.num_generated_tokens,
            "verification_score": self.verification_score,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "errors": self.errors,
        }


@dataclass
class PipelineResult:
    """Pipeline execution result."""

    query: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_documents: list[Any] = field(default_factory=list)
    reranked_documents: list[Any] = field(default_factory=list)
    metrics: PipelineMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """
    Unified RAG Pipeline orchestrating all stages.

    Usage:
        config = PipelineConfig(
            retrieval_strategy=RetrievalStrategy.HYBRID,
            enable_rerank=True,
            enable_verify=True
        )
        pipeline = RAGPipeline(config)
        pipeline.ingest(documents)
        result = pipeline.run("What is RAG?")
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._components: dict[str, Any] = {}
        self._indexed = False
        self._pipeline_id = str(uuid.uuid4())
        self._init_components()

    def _init_components(self) -> None:
        """Initialize pipeline components."""
        # Lazy imports to avoid circular dependencies
        from .hybrid_search import HybridSearch, HybridSearchConfig
        from .cross_encoder_rerank import CrossEncoderRerank, RerankConfig
        from .multi_query import MultiQuery, MultiQueryConfig
        from .parent_document import ParentDocumentRetriever, ParentDocumentConfig
        from .contextual_retrieval import ContextualRetrieval, ContextualConfig
        from .late_chunking import LateChunking, LateChunkingConfig
        from .metadata_filter import MetadataFilter, MetadataFilterConfig
        from .context_compression import ContextCompression, CompressionConfig
        from .prompt_cache import PromptCache, PromptCacheConfig

        # Initialize retriever based on strategy
        if self.config.retrieval_strategy == RetrievalStrategy.HYBRID:
            search_config = HybridSearchConfig(
                dense_model_name=self.config.embedding_model,
                dense_device=self.config.embedding_device,
            )
            self._components["retriever"] = HybridSearch(search_config)

        elif self.config.retrieval_strategy == RetrievalStrategy.PARENT_DOCUMENT:
            pd_config = ParentDocumentConfig(
                child_embedding_model=self.config.embedding_model,
                child_embedding_device=self.config.embedding_device,
            )
            self._components["retriever"] = ParentDocumentRetriever(pd_config)

        elif self.config.retrieval_strategy == RetrievalStrategy.CONTEXTUAL:
            ctx_config = ContextualConfig(
                embedding_model=self.config.embedding_model,
                embedding_device=self.config.embedding_device,
            )
            self._components["retriever"] = ContextualRetrieval(ctx_config)

        elif self.config.retrieval_strategy == RetrievalStrategy.LATE_CHUNKING:
            lc_config = LateChunkingConfig(
                embedding_model=self.config.embedding_model,
                embedding_device=self.config.embedding_device,
            )
            self._components["retriever"] = LateChunking(lc_config)

        else:
            # Default to hybrid
            search_config = HybridSearchConfig(
                dense_model_name=self.config.embedding_model,
                dense_device=self.config.embedding_device,
            )
            self._components["retriever"] = HybridSearch(search_config)

        # Initialize reranker
        if self.config.enable_rerank:
            rerank_config = RerankConfig(
                model_name=self.config.rerank_model,
                default_top_k=self.config.rerank_top_k,
            )
            self._components["reranker"] = CrossEncoderRerank(rerank_config)

        # Initialize multi-query
        if self.config.multi_query_config:
            self._components["multi_query"] = MultiQuery(self.config.multi_query_config)

        # Initialize metadata filter
        if self.config.metadata_filter_config:
            self._components["metadata_filter"] = MetadataFilter(self.config.metadata_filter_config)

        # Initialize context compression
        if self.config.context_compression_config:
            self._components["compressor"] = ContextCompression(self.config.context_compression_config)

        # Initialize prompt cache
        if self.config.prompt_cache_config:
            self._components["prompt_cache"] = PromptCache(self.config.prompt_cache_config)

    def ingest(
        self,
        documents: list[dict[str, Any]],
        chunker: Any = None,
    ) -> int:
        """
        Ingest documents into the pipeline.

        Args:
            documents: List of dicts with 'content', 'metadata', optional 'id'
            chunker: Optional custom chunker (defaults to config.chunker)

        Returns:
            Number of chunks indexed
        """
        start_time = time.time()
        logger.info(f"Ingesting {len(documents)} documents...")

        chunker = chunker or self.config.chunker

        # Chunk documents if chunker provided
        if chunker:
            all_chunks = []
            for doc in documents:
                chunks = chunker.chunk_code(
                    doc.get("content", ""),
                    # Language detection would go here
                )
                for chunk in chunks:
                    all_chunks.append({
                        "id": chunk.id,
                        "content": chunk.content,
                        "metadata": {**doc.get("metadata", {}), **chunk.metadata},
                    })
            documents = all_chunks

        # Index in retriever
        retriever = self._components.get("retriever")
        if retriever and hasattr(retriever, "index"):
            retriever.index(documents)
            self._indexed = True

        # Also index in other retrievers if they exist
        for name in ["parent_document", "contextual", "late_chunking"]:
            if name in self._components:
                comp = self._components[name]
                if hasattr(comp, "add_documents"):
                    comp.add_documents(documents)

        num_chunks = len(documents)
        self._record_metric("ingest_time", time.time() - start_time)
        self._record_metric("num_chunks_indexed", num_chunks)

        logger.info(f"Ingested {num_chunks} chunks")
        return num_chunks

    def run(
        self,
        query: str,
        top_k: int | None = None,
        stream: bool = False,
    ) -> PipelineResult:
        """
        Run the full RAG pipeline.

        Args:
            query: User query
            top_k: Override retrieval top_k
            stream: Enable streaming generation

        Returns:
            PipelineResult with answer and metadata
        """
        pipeline_id = str(uuid.uuid4())
        metrics = PipelineMetrics(
            pipeline_id=pipeline_id,
            query=query,
            start_time=time.time(),
        )

        logger.info(f"Running pipeline for query: {query}")

        try:
            # Stage 1: Multi-query expansion
            expanded_queries = [query]
            if "multi_query" in self._components:
                mq = self._components["multi_query"]
                expanded = mq.expand(query)
                expanded_queries = [q.query for q in expanded]
                logger.debug(f"Expanded to {len(expanded_queries)} queries")

            # Stage 2: Retrieve
            retrieve_start = time.time()
            all_retrieved = []

            for q in expanded_queries:
                retrieved = self._retrieve(q, top_k or self.config.retrieve_top_k)
                all_retrieved.extend(retrieved)

            # Deduplicate
            seen = set()
            unique_retrieved = []
            for doc in all_retrieved:
                doc_id = getattr(doc, "id", getattr(doc, "doc_id", str(doc)))
                if doc_id not in seen:
                    seen.add(doc_id)
                    unique_retrieved.append(doc)

            metrics.num_retrieved = len(unique_retrieved)
            metrics.stage_timings["retrieve"] = time.time() - retrieve_start

            # Stage 3: Metadata filter
            if "metadata_filter" in self._components:
                filter_start = time.time()
                mf = self._components["metadata_filter"]
                # Convert to dict format for filter
                filter_results = [
                    {
                        "id": getattr(d, "id", getattr(d, "doc_id", i)),
                        "content": getattr(d, "content", str(d)),
                        "metadata": getattr(d, "metadata", {}),
                        "score": getattr(d, "score", 0),
                    }
                    for i, d in enumerate(unique_retrieved)
                ]
                filtered = mf.apply(filter_results)
                unique_retrieved = [
                    type('Doc', (), {
                        'id': r['id'],
                        'content': r['content'],
                        'metadata': r['metadata'],
                        'score': r.get('combined_score', r['score']),
                    })()
                    for r in filtered
                ]
                metrics.stage_timings["filter"] = time.time() - filter_start

            # Stage 4: Rerank
            if self.config.enable_rerank and "reranker" in self._components:
                rerank_start = time.time()
                reranker = self._components["reranker"]
                candidates = [
                    {
                        "id": getattr(d, "id", getattr(d, "doc_id", i)),
                        "content": getattr(d, "content", str(d)),
                        "metadata": getattr(d, "metadata", {}),
                        "rank": i + 1,
                    }
                    for i, d in enumerate(unique_retrieved)
                ]
                reranked = reranker.rerank(query, candidates, top_k=top_k or self.config.rerank_top_k)
                unique_retrieved = reranked
                metrics.num_reranked = len(reranked)
                metrics.stage_timings["rerank"] = time.time() - rerank_start

            # Stage 5: Context compression
            context_sections = []
            for i, doc in enumerate(unique_retrieved):
                context_sections.append(type('Section', (), {
                    'id': f"doc_{i}",
                    'content': getattr(doc, "content", str(doc)),
                    'metadata': getattr(doc, "metadata", {}),
                    'relevance_score': getattr(doc, "score", 1.0),
                })())

            if "compressor" in self._components:
                compress_start = time.time()
                compressor = self._components["compressor"]
                compression_result = compressor.compress(context_sections, query)
                context_sections = compression_result.compressed_sections
                metrics.stage_timings["compress"] = time.time() - compress_start

            # Stage 6: Check prompt cache
            cached_answer = None
            if "prompt_cache" in self._components:
                cache = self._components["prompt_cache"]
                # Build prompt prefix
                context = "\n\n".join(s.content for s in context_sections)
                prompt_prefix = f"Context: {context}\n\nQuestion: {query}"
                cached_answer = cache.get(prompt_prefix, prompt_prefix)
                if cached_answer:
                    metrics.cache_hits += 1
                    logger.info("Cache hit!")
                else:
                    metrics.cache_misses += 1

            # Stage 7: Generate
            if cached_answer:
                answer = cached_answer
                citations = []
            else:
                gen_start = time.time()
                answer, citations = self._generate(query, context_sections)
                metrics.num_generated_tokens = len(answer.split())
                metrics.stage_timings["generate"] = time.time() - gen_start

                # Cache the answer
                if "prompt_cache" in self._components:
                    cache = self._components["prompt_cache"]
                    context = "\n\n".join(s.content for s in context_sections)
                    prompt_prefix = f"Context: {context}\n\nQuestion: {query}"
                    cache.set(prompt_prefix, prompt_prefix, answer, {"citations": citations})

            # Stage 8: Verify
            verification_score = 1.0
            if self.config.enable_verify and "verifier" in self._components:
                verify_start = time.time()
                verifier = self._components["verifier"]
                context = "\n\n".join(s.content for s in context_sections)
                verify_result = verifier.verify(query, answer, context)
                verification_score = verify_result.get("score", 1.0)
                metrics.verification_score = verification_score
                metrics.stage_timings["verify"] = time.time() - verify_start

            metrics.end_time = time.time()

            # Build result
            result = PipelineResult(
                query=query,
                answer=answer,
                citations=citations,
                retrieved_documents=unique_retrieved,
                metrics=metrics,
                metadata={
                    "pipeline_id": pipeline_id,
                    "verification_score": verification_score,
                    "num_sources": len(context_sections),
                },
            )

            # Emit metrics
            if self.config.enable_metrics and self.config.metrics_callback:
                self.config.metrics_callback(metrics.to_dict())

            logger.info(f"Pipeline completed in {metrics.total_time:.2f}s")
            return result

        except Exception as e:
            metrics.end_time = time.time()
            metrics.errors.append(str(e))
            logger.error(f"Pipeline error: {e}")
            raise

    def _retrieve(self, query: str, top_k: int) -> list[Any]:
        """Retrieve documents using configured retriever."""
        retriever = self._components.get("retriever")
        if not retriever:
            return []

        if hasattr(retriever, "search"):
            return retriever.search(query, top_k=top_k)
        elif hasattr(retriever, "retrieve"):
            return retriever.retrieve(query, top_k=top_k)
        return []

    def _generate(self, query: str, sections: list[Any]) -> tuple[str, list[dict]]:
        """Generate answer using generator."""
        generator = self.config.generator

        if not generator:
            # Simple mock generator
            context = "\n\n".join(s.content for s in sections)
            answer = f"Based on the provided context, here's what I found:\n\n{context[:500]}..."
            citations = [{"id": i, "doc_id": s.id, "content": s.content[:200]} for i, s in enumerate(sections)]
            return answer, citations

        # Build context
        context = "\n\n".join(s.content for s in sections)

        # Build prompt with citations
        prompt = self._build_generation_prompt(query, context, sections)

        # Generate
        if hasattr(generator, "generate"):
            answer = generator.generate(prompt)
        elif callable(generator):
            answer = generator(prompt)
        else:
            answer = str(generator)

        # Extract citations (simplified)
        citations = [{"id": i, "doc_id": s.id, "content": s.content[:200]} for i, s in enumerate(sections)]

        return answer, citations

    def _build_generation_prompt(
        self, query: str, context: str, sections: list[Any]
    ) -> str:
        """Build generation prompt with citations."""
        citation_instructions = {
            "numeric": "Cite sources using numeric brackets like [1], [2].",
            "inline": "Cite sources inline like (Source 1).",
            "footnote": "Cite sources as footnotes.",
        }
        instruction = citation_instructions.get(self.config.citation_style, citation_instructions["numeric"])

        return f"""Answer the question based on the provided context.

{instruction}

Context:
{context}

Question: {query}

Answer:"""

    def _record_metric(self, name: str, value: float) -> None:
        """Record a metric."""
        if self.config.enable_metrics and self.config.metrics_callback:
            self.config.metrics_callback({name: value, "pipeline_id": self._pipeline_id})

    def batch_run(self, queries: list[str]) -> list[PipelineResult]:
        """Run pipeline for multiple queries."""
        results = []
        for query in queries:
            try:
                result = self.run(query)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch run error for query '{query}': {e}")
                results.append(PipelineResult(
                    query=query,
                    answer=f"Error: {e}",
                    metrics=PipelineMetrics(
                        pipeline_id=str(uuid.uuid4()),
                        query=query,
                        start_time=time.time(),
                        errors=[str(e)],
                    ),
                ))
        return results

    def get_stats(self) -> dict[str, Any]:
        """Get pipeline statistics."""
        stats = {
            "pipeline_id": self._pipeline_id,
            "indexed": self._indexed,
            "components": list(self._components.keys()),
            "config": {
                "retrieval_strategy": self.config.retrieval_strategy.value,
                "enable_rerank": self.config.enable_rerank,
                "enable_verify": self.config.enable_verify,
            },
        }

        # Add component stats
        for name, comp in self._components.items():
            if hasattr(comp, "get_stats"):
                stats[f"{name}_stats"] = comp.get_stats()
            elif hasattr(comp, "get_stats_dict"):
                stats[f"{name}_stats"] = comp.get_stats_dict()

        return stats

    def save_pipeline(self, path: str) -> None:
        """Save pipeline configuration and index."""
        import json
        config_data = {
            "pipeline_id": self._pipeline_id,
            "config": {
                "retrieval_strategy": self.config.retrieval_strategy.value,
                "embedding_model": self.config.embedding_model,
                "rerank_model": self.config.rerank_model,
                "generator_model": self.config.generator_model,
            },
        }
        with open(path, "w") as f:
            json.dump(config_data, f, indent=2)

        # Save retriever index if it supports it
        retriever = self._components.get("retriever")
        if retriever and hasattr(retriever, "save_index"):
            retriever.save_index(f"{path}.index")

    @classmethod
    def load_pipeline(cls, path: str, generator: Any = None) -> "RAGPipeline":
        """Load pipeline from saved configuration."""
        import json
        with open(path) as f:
            config_data = json.load(f)

        # Reconstruct config
        config = PipelineConfig(
            retrieval_strategy=RetrievalStrategy(config_data["config"]["retrieval_strategy"]),
            embedding_model=config_data["config"]["embedding_model"],
            rerank_model=config_data["config"]["rerank_model"],
            generator_model=config_data["config"]["generator_model"],
        )
        config.generator = generator

        pipeline = cls(config)

        # Load retriever index
        retriever = pipeline._components.get("retriever")
        if retriever and hasattr(retriever, "load_index"):
            pipeline._components["retriever"] = retriever.load_index(f"{path}.index")
            pipeline._indexed = True

        return pipeline
"""
Phase 4 RAG Pipeline - Unified exports for all RAG components.

Modules:
- hybrid_search: Dense + Sparse fusion with Reciprocal Rank Fusion (RRF)
- cross_encoder_rerank: Cross-encoder reranking (BGE, Cohere, ColBERT)
- multi_query: Query expansion (LLM rewrite, decomposition, HyDE)
- ast_chunker: AST-aware code chunking with tree-sitter
- parent_document: Parent-Document retriever (small-to-big)
- late_chunking: Late chunking for long documents
- graphrag: GraphRAG with Graphiti/Neo4j
- agentic_rag: Self-RAG / CRAG with ReAct loop
- contextual_retrieval: Contextual embeddings (Anthropic-style)
- metadata_filter: Metadata filtering with time-decay weighting
- context_compression: Context compression (LLMLingua, selective context)
- prompt_cache: Prompt caching with Redis backend
- rag_pipeline: Unified orchestration pipeline
"""

from .hybrid_search import HybridSearch, HybridSearchConfig
from .cross_encoder_rerank import CrossEncoderRerank, RerankConfig
from .multi_query import MultiQuery, MultiQueryConfig
from .ast_chunker import ASTChunker, ChunkConfig
from .parent_document import ParentDocumentRetriever, ParentDocumentConfig
from .late_chunking import LateChunking, LateChunkingConfig
from .graphrag import GraphRAG, GraphRAGConfig
from .agentic_rag import AgenticRAG, AgenticRAGConfig
from .contextual_retrieval import ContextualRetrieval, ContextualConfig
from .metadata_filter import MetadataFilter, MetadataFilterConfig
from .context_compression import ContextCompression, CompressionConfig
from .prompt_cache import PromptCache, PromptCacheConfig
from .rag_pipeline import RAGPipeline, PipelineConfig

__all__ = [
    "HybridSearch",
    "HybridSearchConfig",
    "CrossEncoderRerank",
    "RerankConfig",
    "MultiQuery",
    "MultiQueryConfig",
    "ASTChunker",
    "ChunkConfig",
    "ParentDocumentRetriever",
    "ParentDocumentConfig",
    "LateChunking",
    "LateChunkingConfig",
    "GraphRAG",
    "GraphRAGConfig",
    "AgenticRAG",
    "AgenticRAGConfig",
    "ContextualRetrieval",
    "ContextualConfig",
    "MetadataFilter",
    "MetadataFilterConfig",
    "ContextCompression",
    "CompressionConfig",
    "PromptCache",
    "PromptCacheConfig",
    "RAGPipeline",
    "PipelineConfig",
]

__version__ = "4.0.0"
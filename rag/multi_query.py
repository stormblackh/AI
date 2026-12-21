"""
P4-T3: Multi-Query Expansion

Provides three query expansion strategies:
1. LLM Rewrite: Generate N query variations using LLM
2. Decomposition: Break complex query into sub-questions
3. HyDE: Generate hypothetical document → embed → search

Supports multiple LLM backends (OpenAI, Anthropic, local via Ollama/vLLM).
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class QueryExpansionStrategy(Enum):
    """Query expansion strategies."""

    LLM_REWRITE = "llm_rewrite"
    DECOMPOSITION = "decomposition"
    HYDE = "hyde"
    ALL = "all"


class LLMBackend(Enum):
    """Supported LLM backends."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    VLLM = "vllm"
    CUSTOM = "custom"


@dataclass
class MultiQueryConfig:
    """Configuration for MultiQuery."""

    # Strategy
    strategy: QueryExpansionStrategy = QueryExpansionStrategy.ALL

    # LLM settings
    llm_backend: LLMBackend = LLMBackend.OPENAI
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str | None = None  # For Ollama/vLLM
    llm_temperature: float = 0.3
    llm_max_tokens: int = 512

    # LLM Rewrite
    rewrite_num_queries: int = 3
    rewrite_prompt_template: str | None = None

    # Decomposition
    decomp_max_subquestions: int = 5
    decomp_prompt_template: str | None = None

    # HyDE
    hyde_num_docs: int = 1
    hyde_prompt_template: str | None = None
    hyde_use_llm_for_doc: bool = True  # If False, use embedding model to generate

    # Embedding for HyDE (when not using LLM)
    hyde_embedding_model: str = "BAAI/bge-base-en-v1.5"

    # Output
    include_original_query: bool = True
    deduplicate: bool = True


@dataclass
class ExpandedQuery:
    """Expanded query with metadata."""

    query: str
    strategy: QueryExpansionStrategy
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    """Abstract LLM client interface."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt."""
        pass

    @abstractmethod
    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        """Generate text for multiple prompts."""
        pass


class OpenAIClient(LLMClient):
    """OpenAI API client."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.3),
            max_tokens=kwargs.get("max_tokens", 512),
        )
        return response.choices[0].message.content or ""

    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        # Simple sequential for now; can be optimized with async
        return [self.generate(p, **kwargs) for p in prompts]


class AnthropicClient(LLMClient):
    """Anthropic API client."""

    def __init__(self, api_key: str, model: str):
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic package not installed. Install with: pip install anthropic")

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 512),
            temperature=kwargs.get("temperature", 0.3),
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text if response.content else ""

    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        return [self.generate(p, **kwargs) for p in prompts]


class OllamaClient(LLMClient):
    """Ollama local client."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        try:
            import ollama
        except ImportError:
            raise ImportError("ollama package not installed. Install with: pip install ollama")

        self.client = ollama.Client(host=base_url)
        self.model = model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            options={
                "temperature": kwargs.get("temperature", 0.3),
                "num_predict": kwargs.get("max_tokens", 512),
            },
        )
        return response.get("response", "")

    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        return [self.generate(p, **kwargs) for p in prompts]


class VLLMClient(LLMClient):
    """vLLM OpenAI-compatible client."""

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.3),
            max_tokens=kwargs.get("max_tokens", 512),
        )
        return response.choices[0].message.content or ""

    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        return [self.generate(p, **kwargs) for p in prompts]


class MultiQuery:
    """
    Multi-query expansion for improved retrieval.

    Usage:
        config = MultiQueryConfig(strategy=QueryExpansionStrategy.ALL)
        mq = MultiQuery(config)
        queries = mq.expand("How to implement RAG pipeline?")
    """

    # Default prompt templates
    DEFAULT_REWRITE_PROMPT = """You are an expert at query reformulation for information retrieval.
Given a user query, generate {num_queries} diverse query variations that would help retrieve relevant documents.
Each variation should use different vocabulary, perspective, or specificity level.

Original query: {query}

Generate {num_queries} query variations (one per line, no numbering):"""

    DEFAULT_DECOMPOSITION_PROMPT = """You are an expert at breaking down complex questions into simpler sub-questions.
Given a complex query, decompose it into {max_subquestions} atomic sub-questions that can be answered independently.
Each sub-question should be specific and answerable.

Complex query: {query}

Generate up to {max_subquestions} sub-questions (one per line, no numbering):"""

    DEFAULT_HYDE_PROMPT = """You are an expert at writing hypothetical documents for retrieval.
Given a query, write a hypothetical document passage that would perfectly answer this query.
The passage should be detailed, factual, and written in the style of the target corpus.

Query: {query}

Write a hypothetical document passage:"""

    def __init__(self, config: MultiQueryConfig | None = None):
        self.config = config or MultiQueryConfig()
        self._llm_client: LLMClient | None = None
        self._embedding_model: Any = None

    def _get_llm_client(self) -> LLMClient:
        """Get or create LLM client."""
        if self._llm_client is not None:
            return self._llm_client

        if self.config.llm_backend == LLMBackend.OPENAI:
            api_key = self.config.llm_api_key or self._get_env("OPENAI_API_KEY")
            self._llm_client = OpenAIClient(api_key, self.config.llm_model, self.config.llm_base_url)
        elif self.config.llm_backend == LLMBackend.ANTHROPIC:
            api_key = self.config.llm_api_key or self._get_env("ANTHROPIC_API_KEY")
            self._llm_client = AnthropicClient(api_key, self.config.llm_model)
        elif self.config.llm_backend == LLMBackend.OLLAMA:
            self._llm_client = OllamaClient(self.config.llm_model, self.config.llm_base_url or "http://localhost:11434")
        elif self.config.llm_backend == LLMBackend.VLLM:
            self._llm_client = VLLMClient(self.config.llm_model, self.config.llm_base_url or "http://localhost:8000/v1", self.config.llm_api_key or "EMPTY")
        else:
            raise ValueError(f"Unsupported LLM backend: {self.config.llm_backend}")

        return self._llm_client

    def _get_env(self, key: str) -> str:
        """Get environment variable or raise error."""
        import os
        value = os.getenv(key)
        if not value:
            raise ValueError(f"Environment variable {key} not set")
        return value

    def _get_embedding_model(self) -> Any:
        """Get embedding model for HyDE (when not using LLM)."""
        if self._embedding_model is not None:
            return self._embedding_model

        from sentence_transformers import SentenceTransformer
        self._embedding_model = SentenceTransformer(self.config.hyde_embedding_model)
        return self._embedding_model

    def _parse_lines(self, text: str) -> list[str]:
        """Parse lines from LLM output, filtering empty lines."""
        lines = [line.strip() for line in text.strip().split("\n")]
        return [line for line in lines if line and not line.startswith(("#", "-", "*", "1.", "2.", "3."))]

    def llm_rewrite(self, query: str) -> list[ExpandedQuery]:
        """Generate query variations using LLM rewrite."""
        prompt = (self.config.rewrite_prompt_template or self.DEFAULT_REWRITE_PROMPT).format(
            query=query, num_queries=self.config.rewrite_num_queries
        )

        client = self._get_llm_client()
        response = client.generate(
            prompt,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

        variations = self._parse_lines(response)
        variations = variations[: self.config.rewrite_num_queries]

        return [
            ExpandedQuery(
                query=var,
                strategy=QueryExpansionStrategy.LLM_REWRITE,
                metadata={"original_query": query, "variation_index": i},
            )
            for i, var in enumerate(variations)
        ]

    def decompose(self, query: str) -> list[ExpandedQuery]:
        """Decompose complex query into sub-questions."""
        prompt = (self.config.decomp_prompt_template or self.DEFAULT_DECOMPOSITION_PROMPT).format(
            query=query, max_subquestions=self.config.decomp_max_subquestions
        )

        client = self._get_llm_client()
        response = client.generate(
            prompt,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

        subquestions = self._parse_lines(response)
        subquestions = subquestions[: self.config.decomp_max_subquestions]

        return [
            ExpandedQuery(
                query=sq,
                strategy=QueryExpansionStrategy.DECOMPOSITION,
                metadata={"original_query": query, "subquestion_index": i},
            )
            for i, sq in enumerate(subquestions)
        ]

    def hyde(self, query: str) -> list[ExpandedQuery]:
        """Generate hypothetical document embeddings (HyDE)."""
        if self.config.hyde_use_llm_for_doc:
            # Use LLM to generate hypothetical document
            prompt = (self.config.hyde_prompt_template or self.DEFAULT_HYDE_PROMPT).format(query=query)

            client = self._get_llm_client()
            response = client.generate(
                prompt,
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
            )

            # Use the generated document as query for embedding-based search
            hypothetical_docs = [response.strip()]
        else:
            # Use embedding model directly (less common)
            hypothetical_docs = [query]

        results = []
        for i, doc in enumerate(hypothetical_docs[: self.config.hyde_num_docs]):
            # Embed the hypothetical document
            embed_model = self._get_embedding_model()
            embedding = embed_model.encode([doc], normalize_embeddings=True)[0]

            results.append(
                ExpandedQuery(
                    query=doc,  # Store the hypothetical doc as "query" for retrieval
                    strategy=QueryExpansionStrategy.HYDE,
                    metadata={
                        "original_query": query,
                        "hyde_index": i,
                        "embedding": embedding.tolist(),
                        "is_hypothetical_doc": True,
                    },
                )
            )

        return results

    def expand(self, query: str) -> list[ExpandedQuery]:
        """
        Expand query using configured strategies.

        Args:
            query: Original query string

        Returns:
            List of ExpandedQuery objects
        """
        all_queries: list[ExpandedQuery] = []

        if self.config.include_original_query:
            all_queries.append(
                ExpandedQuery(
                    query=query,
                    strategy=QueryExpansionStrategy.LLM_REWRITE,  # Mark as original
                    metadata={"is_original": True},
                )
            )

        if self.config.strategy in (QueryExpansionStrategy.LLM_REWRITE, QueryExpansionStrategy.ALL):
            all_queries.extend(self.llm_rewrite(query))

        if self.config.strategy in (QueryExpansionStrategy.DECOMPOSITION, QueryExpansionStrategy.ALL):
            all_queries.extend(self.decompose(query))

        if self.config.strategy in (QueryExpansionStrategy.HYDE, QueryExpansionStrategy.ALL):
            all_queries.extend(self.hyde(query))

        # Deduplicate if requested
        if self.config.deduplicate:
            seen = set()
            unique_queries = []
            for q in all_queries:
                key = q.query.lower().strip()
                if key not in seen:
                    seen.add(key)
                    unique_queries.append(q)
            all_queries = unique_queries

        logger.info(f"Expanded query into {len(all_queries)} variations")
        return all_queries

    def expand_batch(self, queries: list[str]) -> list[list[ExpandedQuery]]:
        """Expand multiple queries."""
        return [self.expand(q) for q in queries]
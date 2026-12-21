"""
P4-T8: Agentic RAG - Self-RAG / CRAG with ReAct Loop

Implements iterative retrieval-generation with self-correction:
1. Retrieve relevant documents
2. Grade relevance (filter noise)
3. Rewrite query if needed (CRAG)
4. Generate answer with citations
5. Verify answer quality
6. Loop until satisfactory or max iterations

Based on Self-RAG (Asai et al.) and CRAG (Yan et al.) papers.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AgenticStep(Enum):
    """Steps in the ReAct loop."""

    RETRIEVE = "retrieve"
    GRADE = "grade"
    REWRITE = "rewrite"
    GENERATE = "generate"
    VERIFY = "verify"
    FINISH = "finish"


class RetrievalStrategy(Enum):
    """Retrieval strategies."""

    HYBRID = "hybrid"
    VECTOR = "vector"
    BM25 = "bm25"
    GRAPH = "graph"
    PARENT_DOCUMENT = "parent_document"


@dataclass
class AgenticRAGConfig:
    """Configuration for AgenticRAG."""

    # Loop control
    max_iterations: int = 5
    min_relevance_score: float = 0.5
    min_verification_score: float = 0.7

    # Retrieval
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    retrieve_top_k: int = 10
    rerank_top_k: int = 5

    # Generation
    generator_model: str = "gpt-4o-mini"
    generator_temperature: float = 0.1
    generator_max_tokens: int = 1024
    citation_style: str = "numeric"  # numeric, inline, footnote

    # Grading
    grader_model: str = "gpt-4o-mini"
    grader_temperature: float = 0.0

    # Rewriting
    rewriter_model: str = "gpt-4o-mini"
    rewriter_temperature: float = 0.3
    max_rewrites: int = 2

    # Verification
    verifier_model: str = "gpt-4o-mini"
    verifier_temperature: float = 0.0

    # Callbacks
    on_step: Callable[[AgenticStep, dict[str, Any]], None] | None = None


@dataclass
class Document:
    """Retrieved document."""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    rank: int = 0


@dataclass
class GradedDocument:
    """Document with relevance grade."""

    document: Document
    relevance_score: float
    is_relevant: bool
    reasoning: str = ""


@dataclass
class AgenticState:
    """State of the agentic RAG loop."""

    query: str
    original_query: str
    iteration: int = 0
    rewrite_count: int = 0

    # Retrieved documents
    retrieved_docs: list[Document] = field(default_factory=list)
    graded_docs: list[GradedDocument] = field(default_factory=list)

    # Generation
    generated_answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)

    # Verification
    verification_score: float = 0.0
    verification_reasoning: str = ""
    is_verified: bool = False

    # History
    history: list[dict[str, Any]] = field(default_factory=list)

    def add_history(self, step: AgenticStep, data: dict[str, Any]) -> None:
        self.history.append({"step": step.value, "iteration": self.iteration, **data})


class AgenticRAG:
    """
    Agentic RAG with Self-RAG/CRAG ReAct loop.

    Usage:
        config = AgenticRAGConfig(max_iterations=5)
        agent = AgenticRAG(config, retriever=my_retriever, generator=my_generator)
        result = agent.run("What is the capital of France?")
    """

    def __init__(
        self,
        config: AgenticRAGConfig | None = None,
        retriever: Any = None,
        reranker: Any = None,
        generator: Any = None,
        grader: Any = None,
        rewriter: Any = None,
        verifier: Any = None,
    ):
        self.config = config or AgenticRAGConfig()
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.grader = grader
        self.rewriter = rewriter
        self.verifier = verifier

        # Default component factories
        self._init_defaults()

    def _init_defaults(self) -> None:
        """Initialize default components if not provided."""
        # These would be initialized with actual implementations
        # For now, they're placeholders that raise NotImplementedError
        pass

    def run(
        self,
        query: str,
        retriever: Any = None,
        reranker: Any = None,
        generator: Any = None,
        grader: Any = None,
        rewriter: Any = None,
        verifier: Any = None,
    ) -> AgenticState:
        """
        Run the agentic RAG loop.

        Args:
            query: User query
            retriever: Retriever instance (must have search(query, top_k) -> list[Document])
            reranker: Reranker instance (must have rerank(query, candidates, top_k) -> list)
            generator: Generator instance (must have generate(prompt, context) -> str)
            grader: Grader instance (must have grade(query, docs) -> list[GradedDocument])
            rewriter: Rewriter instance (must have rewrite(query, context) -> str)
            verifier: Verifier instance (must have verify(query, answer, context) -> (score, reasoning))

        Returns:
            AgenticState with final answer and history
        """
        # Use provided components or instance components
        retriever = retriever or self.retriever
        reranker = reranker or self.reranker
        generator = generator or self.generator
        grader = grader or self.grader
        rewriter = rewriter or self.rewriter
        verifier = verifier or self.verifier

        if not all([retriever, generator, grader]):
            raise ValueError("retriever, generator, and grader are required")

        state = AgenticState(query=query, original_query=query)

        for iteration in range(self.config.max_iterations):
            state.iteration = iteration
            logger.info(f"Agentic RAG iteration {iteration + 1}/{self.config.max_iterations}")

            # Step 1: RETRIEVE
            state = self._step_retrieve(state, retriever, reranker)

            # Step 2: GRADE
            state = self._step_grade(state, grader)

            # Check if we have relevant documents
            relevant_docs = [gd for gd in state.graded_docs if gd.is_relevant]
            if not relevant_docs:
                logger.warning("No relevant documents found")
                if state.rewrite_count < self.config.max_rewrites:
                    # Step 3: REWRITE
                    state = self._step_rewrite(state, rewriter)
                    continue
                else:
                    state.generated_answer = "I couldn't find relevant information to answer your question."
                    state.is_verified = True
                    break

            # Step 4: GENERATE
            state = self._step_generate(state, generator)

            # Step 5: VERIFY
            state = self._step_verify(state, verifier)

            if state.is_verified:
                logger.info("Answer verified successfully")
                break

            # If not verified and can rewrite, rewrite query
            if state.rewrite_count < self.config.max_rewrites:
                state = self._step_rewrite(state, rewriter)
            else:
                logger.warning("Max rewrites reached, returning best answer")
                break

        return state

    def _step_retrieve(
        self, state: AgenticState, retriever: Any, reranker: Any
    ) -> AgenticState:
        """Step 1: Retrieve relevant documents."""
        logger.debug(f"Retrieving for query: {state.query}")

        # Retrieve
        docs = retriever.search(state.query, top_k=self.config.retrieve_top_k)

        # Convert to Document objects if needed
        documents = []
        for i, doc in enumerate(docs):
            if isinstance(doc, Document):
                documents.append(doc)
            elif isinstance(doc, dict):
                documents.append(
                    Document(
                        id=doc.get("id", f"doc_{i}"),
                        content=doc.get("content", ""),
                        metadata=doc.get("metadata", {}),
                        score=doc.get("score", 0.0),
                        rank=i + 1,
                    )
                )
            else:
                # Assume it has content attribute
                documents.append(
                    Document(
                        id=getattr(doc, "id", f"doc_{i}"),
                        content=getattr(doc, "content", str(doc)),
                        metadata=getattr(doc, "metadata", {}),
                        score=getattr(doc, "score", 0.0),
                        rank=i + 1,
                    )
                )

        # Rerank if available
        if reranker and documents:
            candidates = [
                {"id": d.id, "content": d.content, "metadata": d.metadata, "rank": d.rank}
                for d in documents
            ]
            reranked = reranker.rerank(state.query, candidates, top_k=self.config.rerank_top_k)
            # Update documents with reranked order and scores
            reranked_ids = {r.doc_id: r for r in reranked}
            new_docs = []
            for i, reranked_result in enumerate(reranked):
                if reranked_result.doc_id in [d.id for d in documents]:
                    orig_doc = next(d for d in documents if d.id == reranked_result.doc_id)
                    orig_doc.score = reranked_result.score
                    orig_doc.rank = i + 1
                    new_docs.append(orig_doc)
            documents = new_docs

        state.retrieved_docs = documents
        state.add_history(AgenticStep.RETRIEVE, {"num_docs": len(documents), "query": state.query})

        if self.config.on_step:
            self.config.on_step(AgenticStep.RETRIEVE, {"state": state})

        return state

    def _step_grade(self, state: AgenticState, grader: Any) -> AgenticState:
        """Step 2: Grade document relevance."""
        logger.debug(f"Grading {len(state.retrieved_docs)} documents")

        # Prepare documents for grader
        docs_for_grader = [
            {"id": d.id, "content": d.content, "metadata": d.metadata} for d in state.retrieved_docs
        ]

        # Grade
        graded = grader.grade(state.query, docs_for_grader)

        # Convert to GradedDocument
        graded_docs = []
        for g in graded:
            doc = next(d for d in state.retrieved_docs if d.id == g.doc_id)
            graded_docs.append(
                GradedDocument(
                    document=doc,
                    relevance_score=g.score,
                    is_relevant=g.score >= self.config.min_relevance_score,
                    reasoning=g.metadata.get("reasoning", ""),
                )
            )

        state.graded_docs = graded_docs
        state.add_history(
            AgenticStep.GRADE,
            {
                "num_graded": len(graded_docs),
                "num_relevant": sum(1 for g in graded_docs if g.is_relevant),
            },
        )

        if self.config.on_step:
            self.config.on_step(AgenticStep.GRADE, {"state": state})

        return state

    def _step_rewrite(self, state: AgenticState, rewriter: Any) -> AgenticState:
        """Step 3: Rewrite query for better retrieval."""
        logger.debug(f"Rewriting query (attempt {state.rewrite_count + 1})")

        # Build context from previous retrieval
        context = "\n\n".join(
            [
                f"Doc {gd.document.rank}: {gd.document.content[:500]}"
                for gd in state.graded_docs
                if gd.is_relevant
            ][:3]
        )

        # Rewrite
        rewritten_query = rewriter.rewrite(state.original_query, context)

        state.query = rewritten_query
        state.rewrite_count += 1
        state.add_history(
            AgenticStep.REWRITE,
            {"original_query": state.original_query, "rewritten_query": rewritten_query},
        )

        if self.config.on_step:
            self.config.on_step(AgenticStep.REWRITE, {"state": state})

        return state

    def _step_generate(self, state: AgenticState, generator: Any) -> AgenticState:
        """Step 4: Generate answer with citations."""
        logger.debug("Generating answer")

        # Get relevant documents
        relevant_docs = [gd.document for gd in state.graded_docs if gd.is_relevant]

        # Build context with citations
        context_parts = []
        citations = []

        for i, doc in enumerate(relevant_docs):
            citation_id = i + 1
            context_parts.append(f"[{citation_id}] {doc.content}")
            citations.append(
                {
                    "id": citation_id,
                    "doc_id": doc.id,
                    "content": doc.content[:200],
                    "metadata": doc.metadata,
                }
            )

        context = "\n\n".join(context_parts)

        # Build prompt
        prompt = self._build_generation_prompt(state.query, context)

        # Generate
        answer = generator.generate(prompt)

        state.generated_answer = answer
        state.citations = citations
        state.add_history(
            AgenticStep.GENERATE,
            {"answer_length": len(answer), "num_citations": len(citations)},
        )

        if self.config.on_step:
            self.config.on_step(AgenticStep.GENERATE, {"state": state})

        return state

    def _step_verify(self, state: AgenticState, verifier: Any) -> AgenticState:
        """Step 5: Verify answer quality."""
        logger.debug("Verifying answer")

        # Build context from relevant docs
        context = "\n\n".join(
            [gd.document.content for gd in state.graded_docs if gd.is_relevant][:5]
        )

        # Verify
        verification_result = verifier.verify(state.query, state.generated_answer, context)

        state.verification_score = verification_result.get("score", 0.0)
        state.verification_reasoning = verification_result.get("reasoning", "")
        state.is_verified = state.verification_score >= self.config.min_verification_score

        state.add_history(
            AgenticStep.VERIFY,
            {
                "score": state.verification_score,
                "is_verified": state.is_verified,
                "reasoning": state.verification_reasoning,
            },
        )

        if self.config.on_step:
            self.config.on_step(AgenticStep.VERIFY, {"state": state})

        return state

    def _build_generation_prompt(self, query: str, context: str) -> str:
        """Build generation prompt with citation instructions."""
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


# Default component implementations (placeholders for user to implement)

class BaseRetriever:
    """Base retriever interface."""

    def search(self, query: str, top_k: int = 10) -> list[Document]:
        raise NotImplementedError


class BaseReranker:
    """Base reranker interface."""

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[Any]:
        raise NotImplementedError


class BaseGenerator:
    """Base generator interface."""

    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class BaseGrader:
    """Base grader interface."""

    def grade(self, query: str, documents: list[dict]) -> list[Any]:
        """Return list of objects with doc_id, score, metadata."""
        raise NotImplementedError


class BaseRewriter:
    """Base rewriter interface."""

    def rewrite(self, query: str, context: str) -> str:
        raise NotImplementedError


class BaseVerifier:
    """Base verifier interface."""

    def verify(self, query: str, answer: str, context: str) -> dict[str, Any]:
        """Return dict with 'score' (0-1) and 'reasoning'."""
        raise NotImplementedError
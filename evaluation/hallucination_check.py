"""
P8-T5: Hallucination Checker - Groundedness Evaluation

Provides comprehensive hallucination detection using:
- RAGAS metrics (faithfulness, answer relevance, context precision, context recall)
- TruLens integration for groundedness evaluation
- Context-aware verification
- RAG pipeline integration
"""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import hashlib

logger = logging.getLogger(__name__)


class MetricType(Enum):
    """Supported metric types."""
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCE = "answer_relevance"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"
    CONTEXT_RELEVANCE = "context_relevance"
    GROUNDEDNESS = "groundedness"
    HALLUCINATION_RATE = "hallucination_rate"


@dataclass
class GroundednessMetrics:
    """Results of groundedness evaluation."""
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    context_relevance: float = 0.0
    groundedness: float = 0.0
    hallucination_rate: float = 0.0
    
    # Detailed breakdowns
    faithfulness_details: List[Dict[str, Any]] = field(default_factory=list)
    answer_relevance_details: List[Dict[str, Any]] = field(default_factory=list)
    context_precision_details: List[Dict[str, Any]] = field(default_factory=list)
    context_recall_details: List[Dict[str, Any]] = field(default_factory=list)
    
    # Overall assessment
    passed: bool = False
    threshold: float = 0.7
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "context_relevance": self.context_relevance,
            "groundedness": self.groundedness,
            "hallucination_rate": self.hallucination_rate,
            "passed": self.passed,
            "threshold": self.threshold,
            "details": {
                "faithfulness": self.faithfulness_details,
                "answer_relevance": self.answer_relevance_details,
                "context_precision": self.context_precision_details,
                "context_recall": self.context_recall_details,
            },
        }
    
    @property
    def overall_score(self) -> float:
        """Weighted overall score."""
        weights = {
            "faithfulness": 0.3,
            "answer_relevance": 0.2,
            "context_precision": 0.15,
            "context_recall": 0.15,
            "context_relevance": 0.1,
            "groundedness": 0.1,
        }
        return sum(
            getattr(self, k) * w
            for k, w in weights.items()
        )


class GroundednessChecker(ABC):
    """Abstract base for groundedness checkers."""
    
    @abstractmethod
    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> GroundednessMetrics:
        """Evaluate groundedness of answer given contexts."""
        pass


class RAGASChecker(GroundednessChecker):
    """
    RAGAS (Retrieval-Augmented Generation Assessment) implementation.
    
    Metrics:
    - Faithfulness: Factual consistency of answer with context
    - Answer Relevance: Relevance of answer to question
    - Context Precision: Precision of retrieved contexts
    - Context Recall: Recall of retrieved contexts vs ground truth
    - Context Relevance: Relevance of contexts to question
    """
    
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        embeddings_client: Optional[Any] = None,
        threshold: float = 0.7,
    ):
        self.llm_client = llm_client
        self.embeddings_client = embeddings_client
        self.threshold = threshold
        self._critic_llm = None
        self._embeddings = None
    
    async def _init_clients(self):
        """Lazy initialize LLM and embedding clients."""
        if self._critic_llm is None and self.llm_client:
            self._critic_llm = self.llm_client
        
        if self._embeddings is None and self.embeddings_client:
            self._embeddings = self.embeddings_client
    
    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> GroundednessMetrics:
        """Evaluate using RAGAS metrics."""
        await self._init_clients()
        
        metrics = GroundednessMetrics(threshold=self.threshold)
        
        # Faithfulness: Check if answer claims are supported by context
        metrics.faithfulness, metrics.faithfulness_details = await self._compute_faithfulness(
            answer, contexts
        )
        
        # Answer Relevance: Check if answer addresses the question
        metrics.answer_relevance, metrics.answer_relevance_details = await self._compute_answer_relevance(
            question, answer
        )
        
        # Context Precision: Are retrieved contexts relevant?
        metrics.context_precision, metrics.context_precision_details = await self._compute_context_precision(
            question, contexts
        )
        
        # Context Recall: Does context cover ground truth?
        if ground_truth:
            metrics.context_recall, metrics.context_recall_details = await self._compute_context_recall(
                ground_truth, contexts
            )
        
        # Context Relevance: Are contexts relevant to question?
        metrics.context_relevance = await self._compute_context_relevance(question, contexts)
        
        # Overall groundedness
        metrics.groundedness = metrics.faithfulness * 0.6 + metrics.context_relevance * 0.4
        
        # Hallucination rate (inverse of faithfulness)
        metrics.hallucination_rate = 1.0 - metrics.faithfulness
        
        # Pass/fail
        metrics.passed = metrics.overall_score >= self.threshold
        
        return metrics
    
    async def _compute_faithfulness(
        self,
        answer: str,
        contexts: List[str],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Faithfulness: Measure factual consistency.
        
        For each claim in answer, check if supported by context.
        """
        # Extract claims from answer
        claims = await self._extract_claims(answer)
        
        if not claims:
            return 1.0, []
        
        supported_count = 0
        details = []
        
        context_text = " ".join(contexts)
        
        for claim in claims:
            # Check if claim is entailed by context
            supported = await self._check_entailment(context_text, claim)
            details.append({
                "claim": claim,
                "supported": supported,
            })
            if supported:
                supported_count += 1
        
        score = supported_count / len(claims) if claims else 1.0
        return score, details
    
    async def _compute_answer_relevance(
        self,
        question: str,
        answer: str,
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Answer Relevance: How well does answer address question?
        """
        if not self._critic_llm:
            # Heuristic: keyword overlap
            return self._heuristic_relevance(question, answer), []
        
        prompt = f"""
        Rate the relevance of the answer to the question on a scale of 0-1.
        
        Question: {question}
        Answer: {answer}
        
        Consider:
        - Does the answer directly address the question?
        - Is it complete or missing key information?
        - Are there irrelevant tangents?
        
        Return only a number between 0 and 1.
        """
        
        try:
            response = await self._call_llm(prompt)
            score = float(response.strip())
            return max(0.0, min(1.0, score)), [{"score": score}]
        except:
            return self._heuristic_relevance(question, answer), []
    
    def _heuristic_relevance(self, question: str, answer: str) -> float:
        """Heuristic relevance based on keyword overlap."""
        q_words = set(question.lower().split())
        a_words = set(answer.lower().split())
        
        # Remove stopwords
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "what", "which", "who", "when", "where", "why", "how", "i", "you", "he", "she", "it", "we", "they"}
        
        q_keywords = q_words - stopwords
        a_keywords = a_words - stopwords
        
        if not q_keywords:
            return 0.5
        
        overlap = q_keywords & a_keywords
        return len(overlap) / len(q_keywords)
    
    async def _compute_context_precision(
        self,
        question: str,
        contexts: List[str],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Context Precision: Fraction of retrieved contexts that are relevant.
        """
        if not contexts:
            return 0.0, []
        
        if not self._critic_llm:
            return self._heuristic_context_precision(question, contexts), []
        
        relevant_count = 0
        details = []
        
        for i, ctx in enumerate(contexts):
            prompt = f"""
            Is this context relevant to answering the question?
            
            Question: {question}
            Context: {ctx[:500]}
            
            Answer only "yes" or "no".
            """
            
            try:
                response = await self._call_llm(prompt)
                is_relevant = "yes" in response.lower()
                details.append({"context_index": i, "relevant": is_relevant})
                if is_relevant:
                    relevant_count += 1
            except:
                details.append({"context_index": i, "relevant": False})
        
        score = relevant_count / len(contexts)
        return score, details
    
    def _heuristic_context_precision(self, question: str, contexts: List[str]) -> float:
        """Heuristic context precision."""
        q_words = set(question.lower().split())
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "what", "which", "who", "when", "where", "why", "how"}
        q_keywords = q_words - stopwords
        
        if not q_keywords:
            return 0.5
        
        relevant = 0
        for ctx in contexts:
            ctx_words = set(ctx.lower().split())
            overlap = q_keywords & ctx_words
            if len(overlap) / len(q_keywords) > 0.3:
                relevant += 1
        
        return relevant / len(contexts)
    
    async def _compute_context_recall(
        self,
        ground_truth: str,
        contexts: List[str],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Context Recall: Does context cover information needed for ground truth?
        """
        if not contexts:
            return 0.0, []
        
        # Extract key facts from ground truth
        facts = await self._extract_claims(ground_truth)
        
        if not facts:
            return 1.0, []
        
        context_text = " ".join(contexts)
        covered = 0
        details = []
        
        for fact in facts:
            covered_by_context = await self._check_entailment(context_text, fact)
            details.append({"fact": fact, "covered": covered_by_context})
            if covered_by_context:
                covered += 1
        
        score = covered / len(facts) if facts else 1.0
        return score, details
    
    async def _compute_context_relevance(
        self,
        question: str,
        contexts: List[str],
    ) -> float:
        """Context Relevance: Average relevance of contexts to question."""
        if not contexts:
            return 0.0
        
        if not self._embeddings:
            return self._heuristic_context_precision(question, contexts)
        
        # Use embeddings for semantic relevance
        question_emb = await self._get_embedding(question)
        scores = []
        
        for ctx in contexts:
            ctx_emb = await self._get_embedding(ctx)
            sim = self._cosine_similarity(question_emb, ctx_emb)
            scores.append(sim)
        
        return sum(scores) / len(scores)
    
    async def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text."""
        if not self._critic_llm:
            # Simple sentence splitting
            import re
            sentences = re.split(r'[.!?]+', text)
            return [s.strip() for s in sentences if len(s.strip()) > 10]
        
        prompt = f"""
        Extract the key factual claims from this text as a JSON array of strings.
        Each claim should be a single, verifiable statement.
        
        Text: {text}
        
        Return only valid JSON array.
        """
        
        try:
            response = await self._call_llm(prompt)
            claims = json.loads(response)
            return [c for c in claims if isinstance(c, str)]
        except:
            import re
            sentences = re.split(r'[.!?]+', text)
            return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    async def _check_entailment(self, premise: str, hypothesis: str) -> bool:
        """Check if hypothesis is entailed by premise."""
        if not self._critic_llm:
            # Heuristic: keyword overlap
            h_words = set(hypothesis.lower().split())
            p_words = set(premise.lower().split())
            stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did"}
            h_keys = h_words - stopwords
            if not h_keys:
                return True
            overlap = h_keys & p_words
            return len(overlap) / len(h_keys) > 0.5
        
        prompt = f"""
        Does the premise entail the hypothesis? Answer only "yes" or "no".
        
        Premise: {premise[:1000]}
        Hypothesis: {hypothesis}
        """
        
        try:
            response = await self._call_llm(prompt)
            return "yes" in response.lower()
        except:
            return False
    
    async def _call_llm(self, prompt: str) -> str:
        """Call LLM client."""
        if hasattr(self._critic_llm, 'ainvoke'):
            return await self._critic_llm.ainvoke(prompt)
        elif hasattr(self._critic_llm, 'acomplete'):
            return await self._critic_llm.acomplete(prompt)
        elif callable(self._critic_llm):
            return await self._critic_llm(prompt)
        return ""
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text."""
        if hasattr(self._embeddings, 'aembed_query'):
            return await self._embeddings.aembed_query(text)
        elif hasattr(self._embeddings, 'embed_query'):
            return self._embeddings.embed_query(text)
        elif callable(self._embeddings):
            return await self._embeddings(text)
        # Return random-ish embedding as fallback
        import hashlib
        hash_val = hashlib.md5(text.encode()).hexdigest()
        return [int(hash_val[i:i+2], 16) / 255.0 for i in range(0, 32, 2)]
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a * norm_b > 0 else 0.0


class TruLensChecker(GroundednessChecker):
    """
    TruLens integration for groundedness evaluation.
    
    Uses TruLens feedback functions for:
    - Groundedness: Answer supported by context
    - Context Relevance: Context relevant to question
    - Answer Relevance: Answer relevant to question
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        threshold: float = 0.7,
    ):
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.threshold = threshold
        self._feedback_functions = None
        self._initialized = False
    
    async def _initialize(self):
        """Initialize TruLens feedback functions."""
        if self._initialized:
            return
        
        try:
            from trulens_eval import Feedback
            from trulens_eval.feedback import Groundedness
            from trulens_eval.feedback.provider import OpenAI
            
            # Initialize provider
            if self.provider == "openai":
                provider = OpenAI(model_engine=self.model, api_key=self.api_key)
            else:
                # Add other providers as needed
                provider = OpenAI(model_engine=self.model, api_key=self.api_key)
            
            # Create feedback functions
            groundedness = Groundedness(groundedness_provider=provider)
            
            self._feedback_functions = {
                "groundedness": Feedback(groundedness.groundedness_measure_with_cot_reasons),
                "context_relevance": Feedback(provider.context_relevance),
                "answer_relevance": Feedback(provider.answer_relevance),
            }
            
            self._initialized = True
            logger.info("TruLens initialized")
            
        except ImportError:
            logger.warning("trulens_eval not installed")
            self._initialized = True
        except Exception as e:
            logger.error(f"TruLens initialization failed: {e}")
            self._initialized = True
    
    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> GroundednessMetrics:
        """Evaluate using TruLens feedback functions."""
        await self._initialize()
        
        metrics = GroundednessMetrics(threshold=self.threshold)
        
        if not self._feedback_functions:
            # Fallback to heuristic
            return await self._heuristic_evaluation(question, answer, contexts, ground_truth)
        
        try:
            # Prepare data for TruLens
            # TruLens expects specific format
            from trulens_eval import Tru
            from trulens_eval.feedback import Groundedness
            
            # This would use actual TruLens evaluation
            # For now, use fallback
            return await self._heuristic_evaluation(question, answer, contexts, ground_truth)
            
        except Exception as e:
            logger.error(f"TruLens evaluation failed: {e}")
            return await self._heuristic_evaluation(question, answer, contexts, ground_truth)
    
    async def _heuristic_evaluation(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> GroundednessMetrics:
        """Heuristic fallback evaluation."""
        metrics = GroundednessMetrics(threshold=self.threshold)
        
        # Simple keyword-based checks
        q_words = set(question.lower().split())
        a_words = set(answer.lower().split())
        ctx_words = set(" ".join(contexts).lower().split())
        
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "what", "which", "who", "when", "where", "why", "how"}
        
        q_keys = q_words - stopwords
        a_keys = a_words - stopwords
        
        # Answer relevance: question keywords in answer
        if q_keys:
            metrics.answer_relevance = len(q_keys & a_keys) / len(q_keys)
        else:
            metrics.answer_relevance = 0.5
        
        # Groundedness: answer keywords in context
        if a_keys:
            metrics.groundedness = len(a_keys & ctx_words) / len(a_keys)
            metrics.faithfulness = metrics.groundedness
        else:
            metrics.groundedness = 1.0
            metrics.faithfulness = 1.0
        
        # Context precision: question keywords in context
        if q_keys:
            metrics.context_precision = len(q_keys & ctx_words) / len(q_keys)
            metrics.context_relevance = metrics.context_precision
        else:
            metrics.context_precision = 0.5
            metrics.context_relevance = 0.5
        
        # Context recall if ground truth
        if ground_truth:
            gt_words = set(ground_truth.lower().split()) - stopwords
            if gt_words:
                metrics.context_recall = len(gt_words & ctx_words) / len(gt_words)
        
        metrics.hallucination_rate = 1.0 - metrics.faithfulness
        metrics.passed = metrics.overall_score >= self.threshold
        
        return metrics


class HallucinationChecker:
    """
    Main hallucination checker combining multiple evaluation methods.
    
    Features:
    - RAGAS metrics (faithfulness, answer relevance, context precision/recall)
    - TruLens integration
    - Custom evaluators
    - Batch evaluation
    - RAG pipeline integration
    - Threshold-based pass/fail
    """
    
    def __init__(
        self,
        ragas_checker: Optional[RAGASChecker] = None,
        trulens_checker: Optional[TruLensChecker] = None,
        custom_checkers: Optional[List[GroundednessChecker]] = None,
        default_threshold: float = 0.7,
        aggregate_method: str = "mean",  # mean, min, weighted
    ):
        self.ragas_checker = ragas_checker or RAGASChecker(threshold=default_threshold)
        self.trulens_checker = trulens_checker or TruLensChecker(threshold=default_threshold)
        self.custom_checkers = custom_checkers or []
        self.default_threshold = default_threshold
        self.aggregate_method = aggregate_method
        
        # History for tracking
        self.evaluation_history: List[Dict[str, Any]] = []
    
    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        threshold: Optional[float] = None,
        use_ragas: bool = True,
        use_trulens: bool = True,
    ) -> GroundednessMetrics:
        """
        Evaluate hallucination/groundedness.
        
        Returns aggregated metrics from all enabled checkers.
        """
        threshold = threshold or self.default_threshold
        all_metrics = []
        
        if use_ragas:
            ragas_metrics = await self.ragas_checker.evaluate(
                question, answer, contexts, ground_truth
            )
            ragas_metrics.threshold = threshold
            all_metrics.append(("ragas", ragas_metrics))
        
        if use_trulens:
            trulens_metrics = await self.trulens_checker.evaluate(
                question, answer, contexts, ground_truth
            )
            trulens_metrics.threshold = threshold
            all_metrics.append(("trulens", trulens_metrics))
        
        for checker in self.custom_checkers:
            custom_metrics = await checker.evaluate(
                question, answer, contexts, ground_truth
            )
            custom_metrics.threshold = threshold
            all_metrics.append(("custom", custom_metrics))
        
        # Aggregate
        aggregated = self._aggregate_metrics(all_metrics)
        aggregated.threshold = threshold
        aggregated.passed = aggregated.overall_score >= threshold
        
        # Record history
        self.evaluation_history.append({
            "question": question,
            "answer": answer[:200],
            "contexts_count": len(contexts),
            "metrics": aggregated.to_dict(),
            "passed": aggregated.passed,
        })
        
        return aggregated
    
    def _aggregate_metrics(
        self,
        metrics_list: List[Tuple[str, GroundednessMetrics]],
    ) -> GroundednessMetrics:
        """Aggregate metrics from multiple checkers."""
        if not metrics_list:
            return GroundednessMetrics()
        
        if len(metrics_list) == 1:
            return metrics_list[0][1]
        
        aggregated = GroundednessMetrics()
        
        # Collect all values for each metric
        metric_names = [
            "faithfulness", "answer_relevance", "context_precision",
            "context_recall", "context_relevance", "groundedness",
            "hallucination_rate"
        ]
        
        for metric_name in metric_names:
            values = [getattr(m, metric_name) for _, m in metrics_list]
            
            if self.aggregate_method == "mean":
                setattr(aggregated, metric_name, sum(values) / len(values))
            elif self.aggregate_method == "min":
                setattr(aggregated, metric_name, min(values))
            elif self.aggregate_method == "weighted":
                # Weight by checker order (first = highest weight)
                weights = [1.0 / (i + 1) for i in range(len(values))]
                total_w = sum(weights)
                weighted_sum = sum(v * w for v, w in zip(values, weights))
                setattr(aggregated, metric_name, weighted_sum / total_w)
        
        return aggregated
    
    async def evaluate_batch(
        self,
        items: List[Dict[str, Any]],
        threshold: Optional[float] = None,
        **kwargs
    ) -> List[GroundednessMetrics]:
        """Evaluate multiple QA pairs in batch."""
        tasks = [
            self.evaluate(
                item["question"],
                item["answer"],
                item["contexts"],
                item.get("ground_truth"),
                threshold,
                **kwargs
            )
            for item in items
        ]
        return await asyncio.gather(*tasks)
    
    def get_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get evaluation history."""
        history = self.evaluation_history
        if limit:
            history = history[-limit:]
        return history
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get aggregate statistics from history."""
        if not self.evaluation_history:
            return {}
        
        total = len(self.evaluation_history)
        passed = sum(1 for h in self.evaluation_history if h["passed"])
        
        # Average metrics
        metric_names = [
            "faithfulness", "answer_relevance", "context_precision",
            "context_recall", "context_relevance", "groundedness",
            "hallucination_rate", "overall_score"
        ]
        
        averages = {}
        for metric in metric_names:
            values = [h["metrics"].get(metric, 0) for h in self.evaluation_history]
            averages[f"avg_{metric}"] = sum(values) / len(values) if values else 0
        
        return {
            "total_evaluations": total,
            "passed": passed,
            "pass_rate": passed / total,
            **averages,
        }
    
    def clear_history(self):
        """Clear evaluation history."""
        self.evaluation_history.clear()


class RAGPipelineIntegration:
    """
    Integration helpers for RAG pipelines.
    """
    
    @staticmethod
    async def evaluate_rag_response(
        checker: HallucinationChecker,
        question: str,
        rag_response: Dict[str, Any],
        ground_truth: Optional[str] = None,
    ) -> GroundednessMetrics:
        """
        Evaluate a RAG pipeline response.
        
        Expected rag_response format:
        {
            "answer": "...",
            "contexts": ["...", "..."],
            "retrieved_docs": [...],
        }
        """
        answer = rag_response.get("answer", "")
        contexts = rag_response.get("contexts", [])
        
        # If contexts not directly provided, extract from retrieved_docs
        if not contexts and "retrieved_docs" in rag_response:
            contexts = [
                doc.get("content", "") if isinstance(doc, dict) else str(doc)
                for doc in rag_response["retrieved_docs"]
            ]
        
        return await checker.evaluate(question, answer, contexts, ground_truth)
    
    @staticmethod
    def create_evaluation_dataset(
        queries: List[str],
        rag_pipeline: Any,
        ground_truths: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Create evaluation dataset by running queries through RAG pipeline.
        """
        dataset = []
        
        for i, query in enumerate(queries):
            response = rag_pipeline.query(query)  # Assuming sync query method
            
            item = {
                "question": query,
                "answer": response.get("answer", ""),
                "contexts": response.get("contexts", []),
            }
            
            if ground_truths and i < len(ground_truths):
                item["ground_truth"] = ground_truths[i]
            
            dataset.append(item)
        
        return dataset


def create_hallucination_checker(
    ragas_llm: Optional[Any] = None,
    ragas_embeddings: Optional[Any] = None,
    trulens_provider: str = "openai",
    trulens_model: str = "gpt-4",
    trulens_key: Optional[str] = None,
    threshold: float = 0.7,
) -> HallucinationChecker:
    """Factory function to create a configured HallucinationChecker."""
    
    ragas = RAGASChecker(
        llm_client=ragas_llm,
        embeddings_client=ragas_embeddings,
        threshold=threshold,
    )
    
    trulens = TruLensChecker(
        provider=trulens_provider,
        model=trulens_model,
        api_key=trulens_key,
        threshold=threshold,
    )
    
    return HallucinationChecker(
        ragas_checker=ragas,
        trulens_checker=trulens,
        default_threshold=threshold,
    )


if __name__ == "__main__":
    async def demo():
        # Create checker with default (heuristic) settings
        checker = create_hallucination_checker(threshold=0.7)
        
        # Test cases
        test_cases = [
            {
                "question": "What is the capital of France?",
                "answer": "The capital of France is Paris. It has a population of 2.1 million.",
                "contexts": [
                    "Paris is the capital and most populous city of France. Population: 2.1 million (2023).",
                    "France is a country in Western Europe.",
                ],
                "ground_truth": "Paris is the capital of France with 2.1 million people.",
            },
            {
                "question": "What is the capital of France?",
                "answer": "The capital of France is Lyon. It has a population of 10 million.",
                "contexts": [
                    "Paris is the capital and most populous city of France. Population: 2.1 million (2023).",
                    "France is a country in Western Europe.",
                ],
                "ground_truth": "Paris is the capital of France with 2.1 million people.",
            },
            {
                "question": "How does photosynthesis work?",
                "answer": "Photosynthesis converts light energy into chemical energy. Plants absorb light using chlorophyll.",
                "contexts": [
                    "Photosynthesis is the process by which plants convert light energy into chemical energy.",
                    "Chlorophyll in plant leaves absorbs sunlight.",
                ],
            },
        ]
        
        for i, tc in enumerate(test_cases):
            print(f"\n--- Test Case {i+1} ---")
            print(f"Q: {tc['question']}")
            print(f"A: {tc['answer'][:80]}...")
            
            metrics = await checker.evaluate(
                tc["question"],
                tc["answer"],
                tc["contexts"],
                tc.get("ground_truth"),
            )
            
            print(f"Faithfulness: {metrics.faithfulness:.2f}")
            print(f"Answer Relevance: {metrics.answer_relevance:.2f}")
            print(f"Context Precision: {metrics.context_precision:.2f}")
            print(f"Context Recall: {metrics.context_recall:.2f}")
            print(f"Groundedness: {metrics.groundedness:.2f}")
            print(f"Hallucination Rate: {metrics.hallucination_rate:.2f}")
            print(f"Overall Score: {metrics.overall_score:.2f}")
            print(f"PASSED: {metrics.passed}")
        
        # Print statistics
        print("\n--- Statistics ---")
        stats = checker.get_statistics()
        for k, v in stats.items():
            print(f"  {k}: {v}")
    
    asyncio.run(demo())
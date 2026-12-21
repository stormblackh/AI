"""
P22-T3: Multi-Layer Injection Classifier
Three-layer detection: Lakera Guard API, Prompt Guard (DeBERTa ONNX), Custom ONNX Ensemble.
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
import numpy as np

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    ort = None

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    AutoTokenizer = None

logger = logging.getLogger(__name__)


class LayerType(Enum):
    """Detection layer types."""
    LAKERA_GUARD = "lakera_guard"
    PROMPT_GUARD = "prompt_guard"
    CUSTOM_ENSEMBLE = "custom_ensemble"


class ThreatLevel(Enum):
    """Threat severity levels."""
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class LayerResult:
    """Result from a single detection layer."""
    layer: LayerType
    is_injection: bool
    confidence: float
    threat_level: ThreatLevel
    details: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class ClassificationResult:
    """Final classification result from all layers."""
    is_injection: bool
    threat_level: ThreatLevel
    confidence: float
    layer_results: List[LayerResult]
    ensemble_decision: str  # "unanimous", "majority", "weighted", "single_layer"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "is_injection": self.is_injection,
            "threat_level": self.threat_level.name,
            "confidence": self.confidence,
            "ensemble_decision": self.ensemble_decision,
            "layer_results": [
                {
                    "layer": lr.layer.value,
                    "is_injection": lr.is_injection,
                    "confidence": lr.confidence,
                    "threat_level": lr.threat_level.name,
                    "details": lr.details,
                    "latency_ms": lr.latency_ms,
                    "error": lr.error,
                }
                for lr in self.layer_results
            ],
            "metadata": self.metadata,
        }


class LakeraGuardLayer:
    """Layer 1: Lakera Guard API integration."""
    
    DEFAULT_ENDPOINT = "https://api.lakera.ai/v1/prompt-injection"
    DEFAULT_TIMEOUT = 10.0
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.api_key = api_key or os.getenv("LAKERA_API_KEY")
        self.endpoint = endpoint or self.DEFAULT_ENDPOINT
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client
    
    async def classify(self, text: str) -> LayerResult:
        """Classify text using Lakera Guard API."""
        start = time.perf_counter()
        
        if not self.api_key:
            return LayerResult(
                layer=LayerType.LAKERA_GUARD,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error="No API key configured",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        
        try:
            client = await self._get_client()
            headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
            payload = {"input": text}
            
            response = await client.post(self.endpoint, headers=headers, json=payload)
            latency_ms = (time.perf_counter() - start) * 1000
            
            if response.status_code == 200:
                data = response.json()
                # Lakera returns: {"injection": bool, "confidence": float, "details": {...}}
                is_injection = data.get("injection", False)
                confidence = data.get("confidence", 0.0)
                
                threat_level = self._confidence_to_threat(confidence)
                
                return LayerResult(
                    layer=LayerType.LAKERA_GUARD,
                    is_injection=is_injection,
                    confidence=confidence,
                    threat_level=threat_level,
                    details=data.get("details", {}),
                    latency_ms=latency_ms,
                )
            else:
                return LayerResult(
                    layer=LayerType.LAKERA_GUARD,
                    is_injection=False,
                    confidence=0.0,
                    threat_level=ThreatLevel.NONE,
                    error=f"API error: {response.status_code}",
                    latency_ms=latency_ms,
                )
                
        except Exception as e:
            return LayerResult(
                layer=LayerType.LAKERA_GUARD,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error=str(e),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
    
    def _confidence_to_threat(self, confidence: float) -> ThreatLevel:
        if confidence >= 0.9:
            return ThreatLevel.CRITICAL
        elif confidence >= 0.7:
            return ThreatLevel.HIGH
        elif confidence >= 0.5:
            return ThreatLevel.MEDIUM
        elif confidence >= 0.3:
            return ThreatLevel.LOW
        return ThreatLevel.NONE
    
    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()


class PromptGuardLayer:
    """Layer 2: Prompt Guard (DeBERTa ONNX) for local inference."""
    
    DEFAULT_MODEL_PATH = "models/prompt_guard.onnx"
    DEFAULT_TOKENIZER = "microsoft/deberta-v3-base"
    MAX_LENGTH = 512
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        tokenizer_name: Optional[str] = None,
        threshold: float = 0.5,
    ):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.tokenizer_name = tokenizer_name or self.DEFAULT_TOKENIZER
        self.threshold = threshold
        self._session: Optional[ort.InferenceSession] = None
        self._tokenizer = None
        self._initialized = False
    
    def _initialize(self) -> bool:
        """Lazy initialization of ONNX session and tokenizer."""
        if self._initialized:
            return True
            
        if not ONNX_AVAILABLE:
            logger.warning("onnxruntime not available, PromptGuardLayer disabled")
            return False
        
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("transformers not available, PromptGuardLayer disabled")
            return False
        
        if not os.path.exists(self.model_path):
            logger.warning(f"Model not found at {self.model_path}, PromptGuardLayer disabled")
            return False
        
        try:
            self._session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
            self._initialized = True
            return True
        except Exception as e:
            logger.error(f"Failed to initialize PromptGuardLayer: {e}")
            return False
    
    def classify(self, text: str) -> LayerResult:
        """Classify text using local Prompt Guard model."""
        start = time.perf_counter()
        
        if not self._initialize():
            return LayerResult(
                layer=LayerType.PROMPT_GUARD,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error="Layer not initialized",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        
        try:
            # Tokenize
            inputs = self._tokenizer(
                text,
                return_tensors="np",
                max_length=self.MAX_LENGTH,
                truncation=True,
                padding="max_length",
            )
            
            # Run inference
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            outputs = self._session.run(None, ort_inputs)
            
            # Get probability (assuming binary classification output)
            logits = outputs[0]
            probs = self._softmax(logits)
            injection_prob = float(probs[0][1])  # Class 1 = injection
            
            is_injection = injection_prob >= self.threshold
            threat_level = self._prob_to_threat(injection_prob)
            
            return LayerResult(
                layer=LayerType.PROMPT_GUARD,
                is_injection=is_injection,
                confidence=injection_prob,
                threat_level=threat_level,
                details={"logits": logits.tolist(), "threshold": self.threshold},
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            
        except Exception as e:
            return LayerResult(
                layer=LayerType.PROMPT_GUARD,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error=str(e),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)
    
    def _prob_to_threat(self, prob: float) -> ThreatLevel:
        if prob >= 0.9:
            return ThreatLevel.CRITICAL
        elif prob >= 0.7:
            return ThreatLevel.HIGH
        elif prob >= 0.5:
            return ThreatLevel.MEDIUM
        elif prob >= 0.3:
            return ThreatLevel.LOW
        return ThreatLevel.NONE


class CustomEnsembleLayer:
    """Layer 3: Custom ONNX ensemble of multiple specialized models."""
    
    def __init__(
        self,
        model_paths: Dict[str, str],
        tokenizer_name: str = "microsoft/deberta-v3-base",
        weights: Optional[Dict[str, float]] = None,
        threshold: float = 0.5,
        max_length: int = 512,
    ):
        """
        Initialize custom ensemble.
        
        Args:
            model_paths: Dict of model_name -> ONNX model path
            tokenizer_name: HuggingFace tokenizer to use
            weights: Optional weights for each model (default: equal)
            threshold: Decision threshold
            max_length: Max token length
        """
        self.model_paths = model_paths
        self.tokenizer_name = tokenizer_name
        self.weights = weights or {name: 1.0 for name in model_paths}
        self.threshold = threshold
        self.max_length = max_length
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._tokenizer = None
        self._initialized = False
    
    def _initialize(self) -> bool:
        if self._initialized:
            return True
        
        if not ONNX_AVAILABLE or not TRANSFORMERS_AVAILABLE:
            return False
        
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
            for name, path in self.model_paths.items():
                if os.path.exists(path):
                    self._sessions[name] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                else:
                    logger.warning(f"Model {name} not found at {path}")
            
            self._initialized = len(self._sessions) > 0
            return self._initialized
        except Exception as e:
            logger.error(f"Failed to initialize CustomEnsembleLayer: {e}")
            return False
    
    def classify(self, text: str) -> LayerResult:
        """Classify using ensemble of models."""
        start = time.perf_counter()
        
        if not self._initialize() or not self._sessions:
            return LayerResult(
                layer=LayerType.CUSTOM_ENSEMBLE,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error="No models loaded",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        
        try:
            # Tokenize once
            inputs = self._tokenizer(
                text,
                return_tensors="np",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
            )
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            
            # Run all models
            model_probs = {}
            model_details = {}
            
            for name, session in self._sessions.items():
                try:
                    outputs = session.run(None, ort_inputs)
                    logits = outputs[0]
                    probs = self._softmax(logits)
                    injection_prob = float(probs[0][1])
                    model_probs[name] = injection_prob
                    model_details[name] = {"logits": logits.tolist(), "prob": injection_prob}
                except Exception as e:
                    logger.error(f"Model {name} inference failed: {e}")
                    model_probs[name] = 0.0
                    model_details[name] = {"error": str(e)}
            
            # Weighted ensemble
            total_weight = sum(self.weights.get(name, 1.0) for name in model_probs)
            weighted_prob = sum(
                prob * self.weights.get(name, 1.0) / total_weight
                for name, prob in model_probs.items()
            )
            
            is_injection = weighted_prob >= self.threshold
            threat_level = self._prob_to_threat(weighted_prob)
            
            return LayerResult(
                layer=LayerType.CUSTOM_ENSEMBLE,
                is_injection=is_injection,
                confidence=weighted_prob,
                threat_level=threat_level,
                details={
                    "model_probs": model_probs,
                    "model_details": model_details,
                    "weights": self.weights,
                    "threshold": self.threshold,
                },
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            
        except Exception as e:
            return LayerResult(
                layer=LayerType.CUSTOM_ENSEMBLE,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error=str(e),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)
    
    def _prob_to_threat(self, prob: float) -> ThreatLevel:
        if prob >= 0.9:
            return ThreatLevel.CRITICAL
        elif prob >= 0.7:
            return ThreatLevel.HIGH
        elif prob >= 0.5:
            return ThreatLevel.MEDIUM
        elif prob >= 0.3:
            return ThreatLevel.LOW
        return ThreatLevel.NONE


class InjectionClassifier:
    """
    Multi-layer injection classifier with three detection layers:
    1. Lakera Guard API (cloud, high accuracy)
    2. Prompt Guard (DeBERTa ONNX, local, fast)
    3. Custom ONNX Ensemble (specialized models)
    
    Features:
    - Configurable layer selection and weights
    - Multiple ensemble decision strategies
    - Async API for Lakera, sync for local layers
    - Detailed per-layer results
    """
    
    DEFAULT_LAKERA_WEIGHT = 0.4
    DEFAULT_PROMPT_GUARD_WEIGHT = 0.3
    DEFAULT_CUSTOM_WEIGHT = 0.3
    
    def __init__(
        self,
        # Lakera Guard
        lakera_api_key: Optional[str] = None,
        lakera_endpoint: Optional[str] = None,
        lakera_enabled: bool = True,
        # Prompt Guard
        prompt_guard_model: Optional[str] = None,
        prompt_guard_enabled: bool = True,
        # Custom Ensemble
        custom_models: Optional[Dict[str, str]] = None,
        custom_weights: Optional[Dict[str, float]] = None,
        custom_enabled: bool = True,
        # Ensemble
        ensemble_strategy: str = "weighted",  # "unanimous", "majority", "weighted", "single_layer"
        layer_weights: Optional[Dict[LayerType, float]] = None,
        global_threshold: float = 0.5,
    ):
        """
        Initialize the multi-layer classifier.
        
        Args:
            lakera_api_key: Lakera Guard API key
            lakera_endpoint: Custom Lakera endpoint
            lakera_enabled: Enable Lakera Guard layer
            prompt_guard_model: Path to Prompt Guard ONNX model
            prompt_guard_enabled: Enable Prompt Guard layer
            custom_models: Dict of model_name -> path for custom ensemble
            custom_weights: Weights for custom models
            custom_enabled: Enable custom ensemble layer
            ensemble_strategy: Decision strategy
            layer_weights: Weights for each layer in weighted strategy
            global_threshold: Global injection threshold
        """
        self.ensemble_strategy = ensemble_strategy
        self.layer_weights = layer_weights or {
            LayerType.LAKERA_GUARD: self.DEFAULT_LAKERA_WEIGHT,
            LayerType.PROMPT_GUARD: self.DEFAULT_PROMPT_GUARD_WEIGHT,
            LayerType.CUSTOM_ENSEMBLE: self.DEFAULT_CUSTOM_WEIGHT,
        }
        self.global_threshold = global_threshold
        
        # Initialize layers
        self.lakera_layer = None
        if lakera_enabled:
            self.lakera_layer = LakeraGuardLayer(api_key=lakera_api_key, endpoint=lakera_endpoint)
        
        self.prompt_guard_layer = None
        if prompt_guard_enabled:
            self.prompt_guard_layer = PromptGuardLayer(model_path=prompt_guard_model)
        
        self.custom_layer = None
        if custom_enabled and custom_models:
            self.custom_layer = CustomEnsembleLayer(
                model_paths=custom_models,
                weights=custom_weights,
            )
        
        self._active_layers = [
            l for l in [self.lakera_layer, self.prompt_guard_layer, self.custom_layer]
            if l is not None
        ]
    
    async def classify(self, text: str) -> ClassificationResult:
        """
        Classify text for prompt injection using all active layers.
        
        Args:
            text: Input text to classify
            
        Returns:
            ClassificationResult with ensemble decision
        """
        if not text or not text.strip():
            return ClassificationResult(
                is_injection=False,
                threat_level=ThreatLevel.NONE,
                confidence=0.0,
                layer_results=[],
                ensemble_decision="empty_input",
                metadata={"input_length": 0},
            )
        
        # Run all layers
        layer_results = []
        
        # Lakera (async)
        if self.lakera_layer:
            result = await self.lakera_layer.classify(text)
            layer_results.append(result)
        
        # Prompt Guard (sync)
        if self.prompt_guard_layer:
            result = self.prompt_guard_layer.classify(text)
            layer_results.append(result)
        
        # Custom Ensemble (sync)
        if self.custom_layer:
            result = self.custom_layer.classify(text)
            layer_results.append(result)
        
        # Ensemble decision
        return self._make_ensemble_decision(text, layer_results)
    
    def classify_sync(self, text: str) -> ClassificationResult:
        """Synchronous classification (skips Lakera if async not available)."""
        if not text or not text.strip():
            return ClassificationResult(
                is_injection=False,
                threat_level=ThreatLevel.NONE,
                confidence=0.0,
                layer_results=[],
                ensemble_decision="empty_input",
                metadata={"input_length": 0},
            )
        
        layer_results = []
        
        # Run sync layers
        if self.prompt_guard_layer:
            layer_results.append(self.prompt_guard_layer.classify(text))
        if self.custom_layer:
            layer_results.append(self.custom_layer.classify(text))
        
        # Note: Lakera skipped in sync mode
        if self.lakera_layer:
            layer_results.append(LayerResult(
                layer=LayerType.LAKERA_GUARD,
                is_injection=False,
                confidence=0.0,
                threat_level=ThreatLevel.NONE,
                error="Skipped in sync mode",
                latency_ms=0.0,
            ))
        
        return self._make_ensemble_decision(text, layer_results)
    
    def _make_ensemble_decision(
        self,
        text: str,
        layer_results: List[LayerResult],
    ) -> ClassificationResult:
        """Make ensemble decision from layer results."""
        
        # Filter out errored layers for decision
        valid_results = [r for r in layer_results if r.error is None]
        
        if not valid_results:
            return ClassificationResult(
                is_injection=False,
                threat_level=ThreatLevel.NONE,
                confidence=0.0,
                layer_results=layer_results,
                ensemble_decision="all_layers_failed",
                metadata={"input_length": len(text)},
            )
        
        # Strategy: unanimous
        if self.ensemble_strategy == "unanimous":
            is_injection = all(r.is_injection for r in valid_results)
            confidence = min(r.confidence for r in valid_results) if is_injection else max(r.confidence for r in valid_results)
            threat_level = max(r.threat_level for r in valid_results)
            decision = "unanimous"
        
        # Strategy: majority
        elif self.ensemble_strategy == "majority":
            injection_votes = sum(1 for r in valid_results if r.is_injection)
            is_injection = injection_votes > len(valid_results) / 2
            confidence = sum(r.confidence for r in valid_results) / len(valid_results)
            threat_level = max(r.threat_level for r in valid_results)
            decision = "majority"
        
        # Strategy: weighted
        elif self.ensemble_strategy == "weighted":
            total_weight = 0.0
            weighted_sum = 0.0
            weighted_injection_sum = 0.0
            
            for r in valid_results:
                weight = self.layer_weights.get(r.layer, 1.0)
                total_weight += weight
                weighted_sum += r.confidence * weight
                if r.is_injection:
                    weighted_injection_sum += weight
            
            avg_confidence = weighted_sum / total_weight if total_weight > 0 else 0.0
            injection_weight_ratio = weighted_injection_sum / total_weight if total_weight > 0 else 0.0
            is_injection = injection_weight_ratio >= self.global_threshold
            confidence = avg_confidence
            threat_level = max(r.threat_level for r in valid_results)
            decision = "weighted"
        
        # Strategy: single_layer (use highest confidence layer)
        else:
            best_layer = max(valid_results, key=lambda r: r.confidence)
            is_injection = best_layer.is_injection
            confidence = best_layer.confidence
            threat_level = best_layer.threat_level
            decision = f"single_layer:{best_layer.layer.value}"
        
        return ClassificationResult(
            is_injection=is_injection,
            threat_level=threat_level,
            confidence=confidence,
            layer_results=layer_results,
            ensemble_decision=decision,
            metadata={
                "input_length": len(text),
                "active_layers": len(self._active_layers),
                "valid_layers": len(valid_results),
                "strategy": self.ensemble_strategy,
            },
        )
    
    async def close(self):
        """Close async resources."""
        if self.lakera_layer:
            await self.lakera_layer.close()


# Convenience functions
async def quick_classify(
    text: str,
    lakera_api_key: Optional[str] = None,
    prompt_guard_model: Optional[str] = None,
    custom_models: Optional[Dict[str, str]] = None,
) -> ClassificationResult:
    """Quick classification with default settings."""
    classifier = InjectionClassifier(
        lakera_api_key=lakera_api_key,
        prompt_guard_model=prompt_guard_model,
        custom_models=custom_models,
    )
    try:
        return await classifier.classify(text)
    finally:
        await classifier.close()


def quick_classify_sync(
    text: str,
    prompt_guard_model: Optional[str] = None,
    custom_models: Optional[Dict[str, str]] = None,
) -> ClassificationResult:
    """Quick synchronous classification (local layers only)."""
    classifier = InjectionClassifier(
        lakera_enabled=False,
        prompt_guard_model=prompt_guard_model,
        custom_models=custom_models,
    )
    return classifier.classify_sync(text)
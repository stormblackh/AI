"""
P23-T2: PII Detection and Redaction for RAG Systems.

Implements Presidio-based NER with custom recognizers, multi-language support,
and batch processing for PII scrubbing before embedding.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

# Optional imports with graceful degradation
try:
    from presidio_analyzer import AnalyzerEngine, RecognizerResult
    from presidio_anonymizer import AnonymizerEngine, OperatorConfig
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not available. Install with: pip install presidio-analyzer presidio-anonymizer")

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


class PIIEntityType(str, Enum):
    """Standard PII entity types."""
    PERSON = "PERSON"
    EMAIL = "EMAIL_ADDRESS"
    PHONE = "PHONE_NUMBER"
    ADDRESS = "LOCATION"
    SSN = "US_SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IP_ADDRESS = "IP_ADDRESS"
    URL = "URL"
    DATE_TIME = "DATE_TIME"
    IBAN = "IBAN_CODE"
    PASSPORT = "PASSPORT"
    DRIVER_LICENSE = "DRIVER_LICENSE"
    MEDICAL_RECORD = "MEDICAL_RECORD_NUMBER"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    CRYPTO_WALLET = "CRYPTO_WALLET"
    CUSTOM = "CUSTOM"


class RedactionStrategy(str, Enum):
    """Strategy for redacting detected PII."""
    REPLACE = "replace"           # Replace with entity type label
    MASK = "mask"                 # Mask with asterisks
    HASH = "hash"                 # Replace with hash
    REMOVE = "remove"             # Remove entirely
    PSEUDONYMIZE = "pseudonymize" # Replace with consistent pseudonym


@dataclass
class PIIFinding:
    """A detected PII entity."""
    entity_type: str
    start: int
    end: int
    text: str
    score: float
    language: str = "en"
    recognizer: str = ""
    analysis_explanation: str | None = None


@dataclass
class ScrubResult:
    """Result of PII scrubbing operation."""
    original_text: str
    clean_text: str
    findings: list[PIIFinding] = field(default_factory=list)
    language: str = "en"
    processing_time_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "clean_text": self.clean_text,
            "findings": [
                {
                    "entity_type": f.entity_type,
                    "start": f.start,
                    "end": f.end,
                    "text": f.text,
                    "score": f.score,
                    "language": f.language,
                    "recognizer": f.recognizer,
                }
                for f in self.findings
            ],
            "language": self.language,
            "processing_time_ms": self.processing_time_ms,
        }


@dataclass
class CustomRecognizer:
    """Configuration for a custom PII recognizer."""
    name: str
    entity_type: str
    patterns: list[dict[str, Any]]  # regex patterns with score
    context: list[str] | None = None
    supported_language: str = "en"
    version: str = "1.0"


class PIIScrubber:
    """
    PII Detection and Redaction for RAG Systems.
    
    Features:
    - Presidio NER integration with fallback regex
    - Custom recognizers for domain-specific PII
    - Multi-language support (en, es, fr, de, it, pt, nl, etc.)
    - Configurable redaction strategies
    - Batch processing for high throughput
    - Consistent pseudonymization across documents
    
    Example:
        scrubber = PIIScrubber(language="en")
        result = scrubber.scrub("Contact John at john@example.com")
        # result.clean_text -> "Contact [PERSON] at [EMAIL_ADDRESS]"
    """
    
    DEFAULT_LANGUAGE = "en"
    SUPPORTED_LANGUAGES = [
        "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "zh", "ja", "ko"
    ]
    
    def __init__(
        self,
        language: str = DEFAULT_LANGUAGE,
        strategy: RedactionStrategy = RedactionStrategy.REPLACE,
        custom_recognizers: list[CustomRecognizer] | None = None,
        enable_presidio: bool = True,
        score_threshold: float = 0.5,
        pseudonym_salt: str | None = None,
        allowed_entities: list[str] | None = None,
        denied_entities: list[str] | None = None,
    ):
        """
        Initialize PII Scrubber.
        
        Args:
            language: Default language for analysis
            strategy: Redaction strategy to apply
            custom_recognizers: List of custom recognizer configurations
            enable_presidio: Whether to use Presidio (fallback to regex if False/unavailable)
            score_threshold: Minimum confidence score for detection
            pseudonym_salt: Salt for consistent pseudonymization
            allowed_entities: Entity types to allow (skip redaction)
            denied_entities: Entity types to always redact
        """
        self.language = language
        self.strategy = strategy
        self.score_threshold = score_threshold
        self.pseudonym_salt = pseudonym_salt or str(uuid.uuid4())
        self.allowed_entities = set(allowed_entities or [])
        self.denied_entities = set(denied_entities or [])
        
        self._analyzer: Any = None
        self._anonymizer: Any = None
        self._custom_recognizers = custom_recognizers or []
        self._pseudonym_map: dict[str, str] = {}
        self._regex_patterns = self._build_regex_patterns()
        
        if enable_presidio and PRESIDIO_AVAILABLE:
            self._init_presidio()
        else:
            logger.info("Using regex-based PII detection (Presidio disabled/unavailable)")
    
    def _init_presidio(self) -> None:
        """Initialize Presidio analyzer and anonymizer."""
        try:
            # Configure NLP engine for multi-language support
            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [
                    {"lang_code": "en", "model_name": "en_core_web_lg"},
                    {"lang_code": "es", "model_name": "es_core_news_lg"},
                    {"lang_code": "fr", "model_name": "fr_core_news_lg"},
                    {"lang_code": "de", "model_name": "de_core_news_lg"},
                    {"lang_code": "it", "model_name": "it_core_news_lg"},
                    {"lang_code": "pt", "model_name": "pt_core_news_lg"},
                    {"lang_code": "nl", "model_name": "nl_core_news_lg"},
                ],
            }
            
            provider = NlpEngineProvider(nlp_configuration=nlp_config)
            nlp_engine = provider.create_engine()
            
            self._analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
            self._anonymizer = AnonymizerEngine()
            
            # Add custom recognizers
            for rec in self._custom_recognizers:
                self._add_custom_recognizer(rec)
            
            logger.info("Presidio analyzer initialized with multi-language support")
        except Exception as e:
            logger.warning(f"Failed to initialize Presidio: {e}. Falling back to regex.")
            self._analyzer = None
            self._anonymizer = None
    
    def _add_custom_recognizer(self, rec: CustomRecognizer) -> None:
        """Add a custom recognizer to Presidio."""
        if not self._analyzer:
            return
        
        try:
            from presidio_analyzer import Pattern, PatternRecognizer
            
            patterns = [
                Pattern(
                    name=p.get("name", f"{rec.name}_pattern"),
                    regex=p["regex"],
                    score=p.get("score", 0.8),
                )
                for p in rec.patterns
            ]
            
            recognizer = PatternRecognizer(
                supported_entity=rec.entity_type,
                name=rec.name,
                patterns=patterns,
                context=rec.context or [],
                supported_language=rec.supported_language,
                version=rec.version,
            )
            
            self._analyzer.registry.add_recognizer(recognizer)
            logger.debug(f"Added custom recognizer: {rec.name} for {rec.entity_type}")
        except Exception as e:
            logger.error(f"Failed to add custom recognizer {rec.name}: {e}")
    
    def _build_regex_patterns(self) -> dict[str, list[tuple[re.Pattern, float]]]:
        """Build fallback regex patterns for PII detection."""
        return {
            PIIEntityType.EMAIL: [
                (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), 0.95),
            ],
            PIIEntityType.PHONE: [
                (re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'), 0.9),
                (re.compile(r'\b\+?\d{1,3}[-.\s]?\d{1,14}\b'), 0.7),
            ],
            PIIEntityType.SSN: [
                (re.compile(r'\b\d{3}-\d{2}-\d{4}\b'), 0.95),
                (re.compile(r'\b\d{9}\b'), 0.6),
            ],
            PIIEntityType.CREDIT_CARD: [
                (re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b'), 0.85),
            ],
            PIIEntityType.IP_ADDRESS: [
                (re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'), 0.9),
                (re.compile(r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'), 0.9),
            ],
            PIIEntityType.URL: [
                (re.compile(r'https?://[^\s]+'), 0.95),
            ],
            PIIEntityType.IBAN: [
                (re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}\b'), 0.9),
            ],
            PIIEntityType.CRYPTO_WALLET: [
                (re.compile(r'\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b'), 0.85),  # Bitcoin
                (re.compile(r'\b0x[a-fA-F0-9]{40}\b'), 0.9),  # Ethereum
            ],
        }
    
    def scrub(self, text: str, language: str | None = None) -> ScrubResult:
        """
        Scrub PII from a single text.
        
        Args:
            text: Input text to scrub
            language: Override default language
            
        Returns:
            ScrubResult with clean text and findings
        """
        import time
        start_time = time.perf_counter()
        
        lang = language or self.language
        findings = self._analyze(text, lang)
        clean_text = self._redact(text, findings)
        
        processing_time = (time.perf_counter() - start_time) * 1000
        
        return ScrubResult(
            original_text=text,
            clean_text=clean_text,
            findings=findings,
            language=lang,
            processing_time_ms=processing_time,
        )
    
    def scrub_batch(self, texts: list[str], language: str | None = None) -> list[ScrubResult]:
        """
        Scrub PII from multiple texts efficiently.
        
        Args:
            texts: List of input texts
            language: Override default language
            
        Returns:
            List of ScrubResult objects
        """
        return [self.scrub(text, language) for text in texts]
    
    def _analyze(self, text: str, language: str) -> list[PIIFinding]:
        """Analyze text for PII entities."""
        findings = []
        
        # Try Presidio first
        if self._analyzer:
            findings.extend(self._analyze_presidio(text, language))
        
        # Fallback/additional regex detection
        findings.extend(self._analyze_regex(text, language))
        
        # Deduplicate overlapping findings
        findings = self._deduplicate_findings(findings)
        
        # Filter by threshold and allowed/denied lists
        findings = [
            f for f in findings
            if f.score >= self.score_threshold
            and f.entity_type not in self.allowed_entities
            and (not self.denied_entities or f.entity_type in self.denied_entities)
        ]
        
        return findings
    
    def _analyze_presidio(self, text: str, language: str) -> list[PIIFinding]:
        """Analyze using Presidio."""
        findings = []
        
        try:
            results = self._analyzer.analyze(
                text=text,
                language=language,
                score_threshold=self.score_threshold,
            )
            
            for result in results:
                if result.entity_type in self.allowed_entities:
                    continue
                
                findings.append(PIIFinding(
                    entity_type=result.entity_type,
                    start=result.start,
                    end=result.end,
                    text=text[result.start:result.end],
                    score=result.score,
                    language=language,
                    recognizer=result.recognizer or "presidio",
                    analysis_explanation=str(result.analysis_explanation) if result.analysis_explanation else None,
                ))
        except Exception as e:
            logger.error(f"Presidio analysis failed: {e}")
        
        return findings
    
    def _analyze_regex(self, text: str, language: str) -> list[PIIFinding]:
        """Analyze using regex patterns."""
        findings = []
        
        for entity_type, patterns in self._regex_patterns.items():
            if entity_type in self.allowed_entities:
                continue
            
            for pattern, score in patterns:
                for match in pattern.finditer(text):
                    findings.append(PIIFinding(
                        entity_type=entity_type,
                        start=match.start(),
                        end=match.end(),
                        text=match.group(),
                        score=score,
                        language=language,
                        recognizer="regex",
                    ))
        
        return findings
    
    def _deduplicate_findings(self, findings: list[PIIFinding]) -> list[PIIFinding]:
        """Remove overlapping findings, keeping highest score."""
        if not findings:
            return []
        
        # Sort by start position, then by score descending
        findings.sort(key=lambda f: (f.start, -f.score))
        
        deduplicated = []
        for finding in findings:
            overlap = False
            for existing in deduplicated:
                if (finding.start < existing.end and finding.end > existing.start):
                    overlap = True
                    break
            if not overlap:
                deduplicated.append(finding)
        
        return deduplicated
    
    def _redact(self, text: str, findings: list[PIIFinding]) -> str:
        """Apply redaction strategy to text based on findings."""
        if not findings:
            return text
        
        # Sort findings by start position (reverse for in-place replacement)
        findings.sort(key=lambda f: f.start, reverse=True)
        
        result = text
        for finding in findings:
            replacement = self._get_replacement(finding)
            result = result[:finding.start] + replacement + result[finding.end:]
        
        return result
    
    def _get_replacement(self, finding: PIIFinding) -> str:
        """Get replacement text based on strategy."""
        if self.strategy == RedactionStrategy.REPLACE:
            return f"[{finding.entity_type}]"
        
        elif self.strategy == RedactionStrategy.MASK:
            return "*" * len(finding.text)
        
        elif self.strategy == RedactionStrategy.HASH:
            import hashlib
            hash_obj = hashlib.sha256(finding.text.encode())
            return f"[{finding.entity_type}:{hash_obj.hexdigest()[:8]}]"
        
        elif self.strategy == RedactionStrategy.REMOVE:
            return ""
        
        elif self.strategy == RedactionStrategy.PSEUDONYMIZE:
            return self._get_pseudonym(finding)
        
        return f"[{finding.entity_type}]"
    
    def _get_pseudonym(self, finding: PIIFinding) -> str:
        """Get consistent pseudonym for an entity."""
        key = f"{finding.entity_type}:{finding.text}"
        
        if key not in self._pseudonym_map:
            import hashlib
            hash_input = f"{self.pseudonym_salt}:{key}".encode()
            hash_obj = hashlib.sha256(hash_input)
            short_hash = hash_obj.hexdigest()[:8]
            self._pseudonym_map[key] = f"[{finding.entity_type}_{short_hash}]"
        
        return self._pseudonym_map[key]
    
    def add_custom_recognizer(self, recognizer: CustomRecognizer) -> None:
        """Add a custom recognizer at runtime."""
        self._custom_recognizers.append(recognizer)
        if self._analyzer:
            self._add_custom_recognizer(recognizer)
    
    def clear_pseudonym_map(self) -> None:
        """Clear the pseudonymization map."""
        self._pseudonym_map.clear()
    
    def get_pseudonym_map(self) -> dict[str, str]:
        """Get current pseudonym map (for audit/reversal)."""
        return self._pseudonym_map.copy()


# Convenience function for simple usage
def quick_scrub(
    text: str,
    strategy: RedactionStrategy = RedactionStrategy.REPLACE,
    language: str = "en",
) -> str:
    """Quick PII scrub with default settings."""
    scrubber = PIIScrubber(strategy=strategy, language=language)
    return scrubber.scrub(text).clean_text


# Presidio model download helper
def download_spacy_models(languages: list[str] | None = None) -> None:
    """Download required spaCy models for Presidio."""
    if not SPACY_AVAILABLE:
        logger.error("spaCy not installed. Run: pip install spacy")
        return
    
    languages = languages or ["en", "es", "fr", "de", "it", "pt", "nl"]
    
    model_map = {
        "en": "en_core_web_lg",
        "es": "es_core_news_lg",
        "fr": "fr_core_news_lg",
        "de": "de_core_news_lg",
        "it": "it_core_news_lg",
        "pt": "pt_core_news_lg",
        "nl": "nl_core_news_lg",
    }
    
    for lang in languages:
        model = model_map.get(lang)
        if model:
            try:
                spacy.cli.download(model)
                logger.info(f"Downloaded {model}")
            except Exception as e:
                logger.error(f"Failed to download {model}: {e}")

"""
P22: Prompt Security Package
Multi-layer prompt injection defense system.

Components:
- P22-T1: Instruction-Data Separation (instruction_data_sep)
- P22-T2: Spotlighting / Data Marking (spotlighting)
- P22-T3: Multi-Layer Injection Classifier (injection_classifier)
- P22-T4: Indirect Injection Sanitizer (indirect_sanitizer)
- P22-T5: Dual-LLM Quarantine (dual_llm_quarantine)
- P22-T6: Canary Tokens / Honeytokens (canary_tokens)
- P22-T7: Unicode Sanitization (unicode_stripper)
- P22-T8: Context Integrity (context_integrity)

Dependencies: cryptography, onnxruntime, transformers, dnspython, aiodns, httpx
"""

# Version
__version__ = "1.0.0"

# P22-T1: Instruction-Data Separation
from .instruction_data_sep import (
    DelimiterStyle,
    SectionBoundary,
    ParsedResult,
    InstructionDataSeparator,
    quick_wrap_instruction,
    quick_wrap_data,
    quick_parse,
)

# P22-T2: Spotlighting / Data Marking
from .spotlighting import (
    MarkType,
    DataMark,
    SpotlightedText,
    Spotlighting,
    quick_mark,
    quick_extract,
)

# P22-T3: Multi-Layer Injection Classifier
from .injection_classifier import (
    LayerType,
    ThreatLevel,
    LayerResult,
    ClassificationResult,
    LakeraGuardLayer,
    PromptGuardLayer,
    CustomEnsembleLayer,
    InjectionClassifier,
    quick_classify,
    quick_classify_sync,
)

# P22-T4: Indirect Injection Sanitizer
from .indirect_sanitizer import (
    SourceType,
    SanitizationAction,
    ExtractedContent,
    SanitizationResult,
    ContentExtractor,
    WebExtractor,
    EmailExtractor,
    PDFExtractor,
    OCRExtractor,
    InjectionPatternMatcher,
    IndirectSanitizer,
    quick_sanitize,
    quick_sanitize_web,
)

# P22-T5: Dual-LLM Quarantine
from .dual_llm_quarantine import (
    QuarantineMode,
    ReaderRole,
    QuarantineRequest,
    ReaderResult,
    PlannerResult,
    QuarantineResponse,
    LLMInterface,
    MockLLMInterface,
    UntrustedReader,
    PrivilegedPlanner,
    DualLLMQuarantine,
    quick_quarantine,
)

# P22-T6: Canary Tokens / Honeytokens
from .canary_tokens import (
    TokenType,
    TriggerType,
    CanaryToken,
    TriggerAlert,
    CanaryTokenGenerator,
    CanaryTokenDetector,
    CanaryTokens,
    quick_generate_tokens,
    quick_embed_and_check,
)

# P22-T7: Unicode Sanitization
from .unicode_stripper import (
    AnomalyType,
    StripMode,
    UnicodeAnomaly,
    StripResult,
    HomoglyphDetector,
    InvisibleCharDetector,
    ZalgoDetector,
    Base64Detector,
    EntropyDetector,
    UnicodeStripper,
    quick_strip,
    quick_detect,
    quick_stats,
)

# P22-T8: Context Integrity
from .context_integrity import (
    MerkleNode,
    ContextChunk,
    IntegrityProof,
    IntegrityResult,
    MerkleTree,
    ContextIntegrity,
    StreamingContextIntegrity,
    quick_hash_context,
    quick_verify_context,
    create_integrity_proof,
    verify_integrity_proof,
)

# Public API
__all__ = [
    # Version
    "__version__",
    
    # P22-T1: Instruction-Data Separation
    "DelimiterStyle",
    "SectionBoundary",
    "ParsedResult",
    "InstructionDataSeparator",
    "quick_wrap_instruction",
    "quick_wrap_data",
    "quick_parse",
    
    # P22-T2: Spotlighting
    "MarkType",
    "DataMark",
    "SpotlightedText",
    "Spotlighting",
    "quick_mark",
    "quick_extract",
    
    # P22-T3: Injection Classifier
    "LayerType",
    "ThreatLevel",
    "LayerResult",
    "ClassificationResult",
    "LakeraGuardLayer",
    "PromptGuardLayer",
    "CustomEnsembleLayer",
    "InjectionClassifier",
    "quick_classify",
    "quick_classify_sync",
    
    # P22-T4: Indirect Sanitizer
    "SourceType",
    "SanitizationAction",
    "ExtractedContent",
    "SanitizationResult",
    "ContentExtractor",
    "WebExtractor",
    "EmailExtractor",
    "PDFExtractor",
    "OCRExtractor",
    "InjectionPatternMatcher",
    "IndirectSanitizer",
    "quick_sanitize",
    "quick_sanitize_web",
    
    # P22-T5: Dual-LLM Quarantine
    "QuarantineMode",
    "ReaderRole",
    "QuarantineRequest",
    "ReaderResult",
    "PlannerResult",
    "QuarantineResponse",
    "LLMInterface",
    "MockLLMInterface",
    "UntrustedReader",
    "PrivilegedPlanner",
    "DualLLMQuarantine",
    "quick_quarantine",
    
    # P22-T6: Canary Tokens
    "TokenType",
    "TriggerType",
    "CanaryToken",
    "TriggerAlert",
    "CanaryTokenGenerator",
    "CanaryTokenDetector",
    "CanaryTokens",
    "quick_generate_tokens",
    "quick_embed_and_check",
    
    # P22-T7: Unicode Stripper
    "AnomalyType",
    "StripMode",
    "UnicodeAnomaly",
    "StripResult",
    "HomoglyphDetector",
    "InvisibleCharDetector",
    "ZalgoDetector",
    "Base64Detector",
    "EntropyDetector",
    "UnicodeStripper",
    "quick_strip",
    "quick_detect",
    "quick_stats",
    
    # P22-T8: Context Integrity
    "MerkleNode",
    "ContextChunk",
    "IntegrityProof",
    "IntegrityResult",
    "MerkleTree",
    "ContextIntegrity",
    "StreamingContextIntegrity",
    "quick_hash_context",
    "quick_verify_context",
    "create_integrity_proof",
    "verify_integrity_proof",
]


# Convenience: Full pipeline factory
def create_security_pipeline(
    # Classifier config
    lakera_api_key: Optional[str] = None,
    prompt_guard_model: Optional[str] = None,
    custom_models: Optional[Dict[str, str]] = None,
    # Sanitizer config
    dns_domain: Optional[str] = None,
    http_base_url: Optional[str] = None,
    # Unicode config
    strip_mode: StripMode = StripMode.MODERATE,
    # Context integrity config
    chunk_size: int = 1024,
    # Canary config
    enable_canary: bool = True,
) -> Dict[str, Any]:
    """
    Create a complete prompt security pipeline with all components.
    
    Returns:
        Dictionary with all initialized components
    """
    # Classifier
    classifier = InjectionClassifier(
        lakera_api_key=lakera_api_key,
        prompt_guard_model=prompt_guard_model,
        custom_models=custom_models,
    )
    
    # Sanitizer
    sanitizer = IndirectSanitizer(classifier=classifier)
    if dns_domain or http_base_url:
        # Canary tokens for exfil detection
        canary = CanaryTokens(dns_domain=dns_domain, http_base_url=http_base_url)
    else:
        canary = None
    
    # Unicode stripper
    unicode_stripper = UnicodeStripper(strip_mode=strip_mode)
    
    # Context integrity
    context_integrity = ContextIntegrity(chunk_size=chunk_size)
    
    return {
        "classifier": classifier,
        "sanitizer": sanitizer,
        "canary": canary,
        "unicode_stripper": unicode_stripper,
        "context_integrity": context_integrity,
        "spotlighting": Spotlighting(),
        "separator": InstructionDataSeparator(),
    }


# Type hints for optional imports
from typing import Optional, Dict

# Quick access to all quick functions
QUICK_FUNCTIONS = {
    "wrap_instruction": quick_wrap_instruction,
    "wrap_data": quick_wrap_data,
    "parse": quick_parse,
    "mark": quick_mark,
    "extract": quick_extract,
    "classify": quick_classify,
    "classify_sync": quick_classify_sync,
    "sanitize": quick_sanitize,
    "sanitize_web": quick_sanitize_web,
    "quarantine": quick_quarantine,
    "generate_tokens": quick_generate_tokens,
    "embed_and_check": quick_embed_and_check,
    "strip": quick_strip,
    "detect": quick_detect,
    "stats": quick_stats,
    "hash_context": quick_hash_context,
    "verify_context": quick_verify_context,
}
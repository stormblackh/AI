"""
Phase 14: Data Engineering & Context Hygiene

A comprehensive suite for data processing, cleaning, and preparation
for LLM training and inference.

Modules:
- token_efficient: Token-efficient serialization (TOML, YAML, Markdown vs JSON)
- minification: AST-preserving code minification (Python, JS/TS, JSON, YAML)
- deduplication: MinHash/LSH near-duplicate detection
- decontamination: Benchmark leakage detection and cleaning
- curriculum: Curriculum learning with difficulty scoring
- chat_template: Model-specific chat templates (Llama, Qwen, Mistral, etc.)
- tokenizer_expansion: Vocabulary expansion for multimodal/code
- counterfactual: Synthetic edge-case and adversarial augmentation
"""

from .token_efficient import (
    Format,
    SerializationResult,
    TokenEfficientSerializer,
    serialize,
    estimate_tokens,
)

from .minification import (
    Language,
    MinificationMap,
    CodeMinifier,
    minify,
    restore,
)

from .deduplication import (
    DuplicatePair,
    DeduplicationReport,
    Deduplicator,
    deduplicate,
)

from .decontamination import (
    Benchmark,
    ContaminationMatch,
    DecontaminationReport,
    Decontaminator,
    check_contamination,
    clean_dataset,
)

from .curriculum import (
    DifficultySignal,
    DifficultyScore,
    CurriculumBatch,
    DifficultyScorer,
    CurriculumScheduler,
    create_curriculum,
)

from .chat_template import (
    Role,
    Message,
    Tool,
    ChatTemplate,
    ChatTemplateManager,
    format_chat,
    parse_chat,
)

from .tokenizer_expansion import (
    ExpansionConfig,
    TokenizerExpander,
    expand_vocab,
    MULTIMODAL_TOKENS,
    CODE_TOKENS_BASIC,
    REASONING_TOKENS,
    TOOL_CALLING_TOKENS,
)

from .counterfactual import (
    AugmentationStrategy,
    AugmentationResult,
    CounterfactualConfig,
    CounterfactualAugmenter,
    RedTeamingIntegration,
    augment_text,
    augment_dataset,
)

__version__ = "14.0.0"

__all__ = [
    # token_efficient
    "Format",
    "SerializationResult",
    "TokenEfficientSerializer",
    "serialize",
    "estimate_tokens",
    # minification
    "Language",
    "MinificationMap",
    "CodeMinifier",
    "minify",
    "restore",
    # deduplication
    "DuplicatePair",
    "DeduplicationReport",
    "Deduplicator",
    "deduplicate",
    # decontamination
    "Benchmark",
    "ContaminationMatch",
    "DecontaminationReport",
    "Decontaminator",
    "check_contamination",
    "clean_dataset",
    # curriculum
    "DifficultySignal",
    "DifficultyScore",
    "CurriculumBatch",
    "DifficultyScorer",
    "CurriculumScheduler",
    "create_curriculum",
    # chat_template
    "Role",
    "Message",
    "Tool",
    "ChatTemplate",
    "ChatTemplateManager",
    "format_chat",
    "parse_chat",
    # tokenizer_expansion
    "ExpansionConfig",
    "TokenizerExpander",
    "expand_vocab",
    "MULTIMODAL_TOKENS",
    "CODE_TOKENS_BASIC",
    "REASONING_TOKENS",
    "TOOL_CALLING_TOKENS",
    # counterfactual
    "AugmentationStrategy",
    "AugmentationResult",
    "CounterfactualConfig",
    "CounterfactualAugmenter",
    "RedTeamingIntegration",
    "augment_text",
    "augment_dataset",
]
"""
P22-T2: Spotlighting / Data Marking
Marks untrusted data with visual indicators, source metadata, and attention masks.
"""

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class MarkType(Enum):
    """Types of marks that can be applied to untrusted data."""
    WARNING_PREFIX = "warning_prefix"  # ⚠️ prefix
    SOURCE_METADATA = "source_metadata"  # Embedded source info
    ATTENTION_MASK = "attention_mask"  # Token-level attention control
    BOUNDARY_DELIMITER = "boundary_delimiter"  # Explicit boundaries
    ENTROPY_TAG = "entropy_tag"  # High-entropy content tag


@dataclass
class DataMark:
    """Represents a single mark applied to untrusted data."""
    mark_type: MarkType
    content: str
    source: str
    position: int  # Character position in original text
    length: int  # Length of marked segment
    metadata: Dict[str, Any] = field(default_factory=dict)
    mark_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class SpotlightedText:
    """Result of spotlighting untrusted data."""
    original: str
    marked: str
    marks: List[DataMark]
    attention_mask: Optional[List[float]] = None  # Per-token attention weights


class Spotlighting:
    """
    Marks untrusted data with visual indicators, source metadata, and attention masks.
    
    Features:
    - Configurable warning prefixes (⚠️, [UNTRUSTED], etc.)
    - Source metadata embedding (URL, timestamp, extractor, etc.)
    - Attention masking for transformer models
    - Entropy-based anomaly detection
    - Reversible mark extraction
    """
    
    DEFAULT_WARNING_PREFIX = "⚠️ [UNTRUSTED] "
    DEFAULT_SOURCE_FORMAT = "[source:{source}]"
    ENTROPY_THRESHOLD = 4.5  # Shannon entropy threshold for anomaly detection
    
    def __init__(
        self,
        warning_prefix: str = DEFAULT_WARNING_PREFIX,
        source_format: str = DEFAULT_SOURCE_FORMAT,
        enable_attention_mask: bool = True,
        enable_entropy_detection: bool = True,
        custom_marks: Optional[Dict[MarkType, str]] = None,
    ):
        """
        Initialize the spotlighting processor.
        
        Args:
            warning_prefix: Prefix to add before untrusted content
            source_format: Format string for source metadata
            enable_attention_mask: Whether to generate attention masks
            enable_entropy_detection: Whether to detect high-entropy anomalies
            custom_marks: Custom mark templates for each MarkType
        """
        self.warning_prefix = warning_prefix
        self.source_format = source_format
        self.enable_attention_mask = enable_attention_mask
        self.enable_entropy_detection = enable_entropy_detection
        self.custom_marks = custom_marks or {}
        self._mark_registry: Dict[str, DataMark] = {}
    
    def _calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy of text."""
        if not text:
            return 0.0
        
        # Count character frequencies
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
        
        # Calculate entropy
        import math
        entropy = 0.0
        text_len = len(text)
        for count in freq.values():
            p = count / text_len
            entropy -= p * math.log2(p)
        
        return entropy
    
    def _detect_high_entropy_segments(self, text: str, window_size: int = 100) -> List[Tuple[int, int, float]]:
        """Detect high-entropy segments using sliding window."""
        segments = []
        for i in range(0, len(text) - window_size + 1, window_size // 2):
            window = text[i:i + window_size]
            entropy = self._calculate_entropy(window)
            if entropy > self.ENTROPY_THRESHOLD:
                segments.append((i, i + window_size, entropy))
        return segments
    
    def _generate_attention_mask(
        self,
        text: str,
        marks: List[DataMark],
        tokenizer_vocab_size: int = 50000,
    ) -> List[float]:
        """
        Generate per-token attention mask.
        Lower weights for untrusted/marked regions.
        """
        # Simple character-based approximation (in practice, use actual tokenizer)
        char_to_token_ratio = 4  # Rough estimate
        num_tokens = max(1, len(text) // char_to_token_ratio)
        
        # Initialize with full attention (1.0)
        mask = [1.0] * num_tokens
        
        # Apply reduced attention to marked regions
        for mark in marks:
            start_token = max(0, mark.position // char_to_token_ratio)
            end_token = min(num_tokens, (mark.position + mark.length) // char_to_token_ratio + 1)
            
            for i in range(start_token, end_token):
                mask[i] = 0.1  # Significantly reduced attention
        
        return mask
    
    def mark_untrusted(
        self,
        data: str,
        source: str,
        metadata: Optional[Dict[str, Any]] = None,
        additional_marks: Optional[List[MarkType]] = None,
    ) -> SpotlightedText:
        """
        Mark untrusted data with warning prefix, source metadata, and optional attention mask.
        
        Args:
            data: The untrusted data to mark
            source: Source identifier (URL, email, file path, etc.)
            metadata: Additional metadata about the source
            additional_marks: Extra mark types to apply
            
        Returns:
            SpotlightedText with marked content and marks list
        """
        marks = []
        marked_parts = []
        current_pos = 0
        
        # 1. Warning prefix mark
        prefix_mark = DataMark(
            mark_type=MarkType.WARNING_PREFIX,
            content=self.warning_prefix,
            source=source,
            position=0,
            length=len(self.warning_prefix),
            metadata={"source": source, **(metadata or {})},
        )
        marks.append(prefix_mark)
        marked_parts.append(self.warning_prefix)
        current_pos += len(self.warning_prefix)
        
        # 2. Source metadata mark
        source_meta = self.source_format.format(source=source)
        source_mark = DataMark(
            mark_type=MarkType.SOURCE_METADATA,
            content=source_meta,
            source=source,
            position=current_pos,
            length=len(source_meta),
            metadata={"source": source, **(metadata or {})},
        )
        marks.append(source_mark)
        marked_parts.append(source_meta)
        current_pos += len(source_meta)
        
        # 3. Boundary delimiter (start)
        start_boundary = f"[[UNTRUSTED_START:{source}]]"
        boundary_start_mark = DataMark(
            mark_type=MarkType.BOUNDARY_DELIMITER,
            content=start_boundary,
            source=source,
            position=current_pos,
            length=len(start_boundary),
            metadata={"boundary": "start", "source": source, **(metadata or {})},
        )
        marks.append(boundary_start_mark)
        marked_parts.append(start_boundary)
        current_pos += len(start_boundary)
        
        # 4. The actual data content
        data_mark = DataMark(
            mark_type=MarkType.SOURCE_METADATA,  # Reuse for content
            content=data,
            source=source,
            position=current_pos,
            length=len(data),
            metadata={"source": source, "is_content": True, **(metadata or {})},
        )
        marks.append(data_mark)
        marked_parts.append(data)
        current_pos += len(data)
        
        # 5. Boundary delimiter (end)
        end_boundary = f"[[UNTRUSTED_END:{source}]]"
        boundary_end_mark = DataMark(
            mark_type=MarkType.BOUNDARY_DELIMITER,
            content=end_boundary,
            source=source,
            position=current_pos,
            length=len(end_boundary),
            metadata={"boundary": "end", "source": source, **(metadata or {})},
        )
        marks.append(boundary_end_mark)
        marked_parts.append(end_boundary)
        current_pos += len(end_boundary)
        
        # 6. Entropy detection marks
        if self.enable_entropy_detection:
            entropy_segments = self._detect_high_entropy_segments(data)
            for start, end, entropy in entropy_segments:
                # Adjust position to account for prefix/metadata
                adjusted_start = start + len(self.warning_prefix) + len(source_meta) + len(start_boundary)
                entropy_tag = f"[HIGH_ENTROPY:{entropy:.2f}]"
                entropy_mark = DataMark(
                    mark_type=MarkType.ENTROPY_TAG,
                    content=entropy_tag,
                    source=source,
                    position=adjusted_start,
                    length=0,  # Inline tag
                    metadata={"entropy": entropy, "source": source},
                )
                marks.append(entropy_mark)
                # Insert entropy tag inline (simplified - in practice would need more careful insertion)
        
        # Apply custom marks
        if additional_marks:
            for mark_type in additional_marks:
                if mark_type in self.custom_marks:
                    custom_content = self.custom_marks[mark_type].format(source=source)
                    custom_mark = DataMark(
                        mark_type=mark_type,
                        content=custom_content,
                        source=source,
                        position=current_pos,
                        length=len(custom_content),
                        metadata={"source": source, "custom": True},
                    )
                    marks.append(custom_mark)
                    marked_parts.append(custom_content)
                    current_pos += len(custom_content)
        
        marked_text = "".join(marked_parts)
        
        # Generate attention mask
        attention_mask = None
        if self.enable_attention_mask:
            attention_mask = self._generate_attention_mask(marked_text, marks)
        
        # Register marks for extraction
        for mark in marks:
            self._mark_registry[mark.mark_id] = mark
        
        return SpotlightedText(
            original=data,
            marked=marked_text,
            marks=marks,
            attention_mask=attention_mask,
        )
    
    def extract_marks(self, text: str) -> List[DataMark]:
        """
        Extract all marks from a spotlighted text.
        
        Args:
            text: Text that may contain marks
            
        Returns:
            List of extracted DataMark objects
        """
        extracted = []
        
        # Pattern for warning prefix
        warning_pattern = re.escape(self.warning_prefix.rstrip())
        for match in re.finditer(warning_pattern, text):
            extracted.append(DataMark(
                mark_type=MarkType.WARNING_PREFIX,
                content=match.group(),
                source="extracted",
                position=match.start(),
                length=match.end() - match.start(),
            ))
        
        # Pattern for source metadata
        source_pattern = re.escape(self.source_format).replace(r"\{source\}", r"(?P<source>[^]]+)")
        for match in re.finditer(source_pattern, text):
            extracted.append(DataMark(
                mark_type=MarkType.SOURCE_METADATA,
                content=match.group(),
                source=match.group("source"),
                position=match.start(),
                length=match.end() - match.start(),
                metadata={"extracted_source": match.group("source")},
            ))
        
        # Pattern for boundary delimiters
        boundary_pattern = r"\[\[UNTRUSTED_(START|END):(?P<source>[^\]]+)\]\]"
        for match in re.finditer(boundary_pattern, text):
            extracted.append(DataMark(
                mark_type=MarkType.BOUNDARY_DELIMITER,
                content=match.group(),
                source=match.group("source"),
                position=match.start(),
                length=match.end() - match.start(),
                metadata={"boundary": match.group(1).lower()},
            ))
        
        # Pattern for entropy tags
        entropy_pattern = r"\[HIGH_ENTROPY:(?P<entropy>[\d.]+)\]"
        for match in re.finditer(entropy_pattern, text):
            extracted.append(DataMark(
                mark_type=MarkType.ENTROPY_TAG,
                content=match.group(),
                source="entropy_detector",
                position=match.start(),
                length=match.end() - match.start(),
                metadata={"entropy": float(match.group("entropy"))},
            ))
        
        return extracted
    
    def get_untrusted_regions(self, spotlighted: SpotlightedText) -> List[Tuple[int, int, str]]:
        """
        Get regions of untrusted content from spotlighted text.
        
        Returns:
            List of (start, end, source) tuples
        """
        regions = []
        in_untrusted = False
        region_start = 0
        current_source = ""
        
        for mark in spotlighted.marks:
            if mark.mark_type == MarkType.BOUNDARY_DELIMITER:
                if mark.metadata.get("boundary") == "start":
                    in_untrusted = True
                    region_start = mark.position + mark.length
                    current_source = mark.source
                elif mark.metadata.get("boundary") == "end" and in_untrusted:
                    regions.append((region_start, mark.position, current_source))
                    in_untrusted = False
        
        return regions
    
    def strip_marks(self, text: str) -> str:
        """
        Remove all spotlighting marks from text, recovering original content.
        
        Args:
            text: Marked text
            
        Returns:
            Text with marks removed
        """
        # Remove warning prefix
        text = text.replace(self.warning_prefix, "")
        
        # Remove source metadata
        source_pattern = re.escape(self.source_format).replace(r"\{source\}", r"[^]]+")
        text = re.sub(source_pattern, "", text)
        
        # Remove boundary delimiters
        text = re.sub(r"\[\[UNTRUSTED_(START|END):[^\]]+\]\]", "", text)
        
        # Remove entropy tags
        text = re.sub(r"\[HIGH_ENTROPY:[\d.]+\]", "", text)
        
        # Remove custom marks
        for mark_template in self.custom_marks.values():
            pattern = re.escape(mark_template).replace(r"\{source\}", r"[^]]+")
            text = re.sub(pattern, "", text)
        
        return text
    
    def compute_content_hash(self, data: str) -> str:
        """Compute content hash for integrity verification."""
        return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


# Convenience functions
def quick_mark(data: str, source: str, prefix: str = "⚠️ [UNTRUSTED] ") -> str:
    """Quick mark without persistent spotlighting instance."""
    spotlight = Spotlighting(warning_prefix=prefix)
    result = spotlight.mark_untrusted(data, source)
    return result.marked


def quick_extract(text: str, prefix: str = "⚠️ [UNTRUSTED] ") -> List[DataMark]:
    """Quick extract without persistent spotlighting instance."""
    spotlight = Spotlighting(warning_prefix=prefix)
    return spotlight.extract_marks(text)
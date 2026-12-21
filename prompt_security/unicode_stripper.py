"""
P22-T7: Unicode Sanitization
Homoglyph/invisible character/Base64 payload stripping.
NFKC normalization, regex filtering, entropy-based anomaly detection.
"""

import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class AnomalyType(Enum):
    """Types of Unicode anomalies detected."""
    HOMOGLYPH = "homoglyph"              # Visually similar characters
    INVISIBLE_CHAR = "invisible_char"    # Zero-width, control characters
    BIDI_OVERRIDE = "bidi_override"      # Right-to-left overrides
    COMBINING_MARKS = "combining_marks"  # Excessive combining characters
    BASE64_PAYLOAD = "base64_payload"    # Suspected Base64 encoded payload
    HIGH_ENTROPY = "high_entropy"        # High Shannon entropy region
    NON_ASCII = "non_ascii"              # Non-ASCII in ASCII-expected context
    ZALGO = "zalgo"                      # Zalgo text (excessive diacritics)
    FORMAT_CONTROL = "format_control"    # Format control characters
    SURROGATE = "surrogate"              # UTF-16 surrogates in UTF-8
    PRIVATE_USE = "private_use"          # Private use area characters


class StripMode(Enum):
    """Modes for stripping anomalies."""
    STRICT = "strict"        # Remove all anomalies
    MODERATE = "moderate"    # Remove dangerous, normalize others
    LENIENT = "lenient"      # Only remove critical (invisible, bidi)
    REPORT_ONLY = "report_only"  # Don't modify, just report


@dataclass
class UnicodeAnomaly:
    """A detected Unicode anomaly."""
    anomaly_type: AnomalyType
    position: int
    length: int
    characters: str
    description: str
    severity: str  # low, medium, high, critical
    codepoints: List[str] = field(default_factory=list)
    replacement: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StripResult:
    """Result of unicode stripping operation."""
    original: str
    cleaned: str
    anomalies: List[UnicodeAnomaly]
    removed_count: int
    normalized: bool
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_length": len(self.original),
            "cleaned_length": len(self.cleaned),
            "anomalies": [
                {
                    "type": a.anomaly_type.value,
                    "position": a.position,
                    "length": a.length,
                    "characters": a.characters,
                    "description": a.description,
                    "severity": a.severity,
                    "codepoints": a.codepoints,
                    "replacement": a.replacement,
                    "metadata": a.metadata,
                }
                for a in self.anomalies
            ],
            "removed_count": self.removed_count,
            "normalized": self.normalized,
            "metadata": self.metadata,
        }


class HomoglyphDetector:
    """Detects homoglyph attacks (visually similar characters)."""
    
    # Common homoglyph mappings (target -> lookalikes)
    HOMOGLYPH_MAP = {
        'a': ['а', 'ɑ', 'α', 'а', 'à', 'á', 'â', 'ã', 'ä', 'å', 'ā', 'ă', 'ą'],
        'b': ['Ь', 'ƅ', 'ḃ', 'ḅ', 'ḇ', 'ƀ', 'ƃ', 'ɓ', 'ᵬ', 'ᶀ'],
        'c': ['с', 'ϲ', 'ƈ', 'ċ', 'ć', 'ĉ', 'č', 'ç', 'ḉ'],
        'd': ['ԁ', 'ď', 'đ', 'ḑ', 'ḋ', 'ḍ', 'ḏ', 'ḓ', 'ḏ', 'ɖ', 'ɗ', 'ᵭ', 'ᶁ'],
        'e': ['е', 'е', 'ē', 'ĕ', 'ė', 'ę', 'ě', 'ê', 'ë', 'è', 'é', 'ĕ', 'ȩ', 'ɇ'],
        'f': ['ƒ', 'ḟ', 'ᵮ', 'ᶂ'],
        'g': ['ɡ', 'ĝ', 'ğ', 'ġ', 'ģ', 'ḡ', 'ǥ', 'ǧ', 'ǵ', 'ɠ', 'ɢ', 'ᵷ', 'ᶃ'],
        'h': ['һ', 'ĥ', 'ħ', 'ḣ', 'ḥ', 'ḧ', 'ḩ', 'ḫ', 'ẖ', 'ħ', 'ɦ', 'ʰ', 'ʱ', 'ᶣ'],
        'i': ['і', 'ι', 'ï', 'ì', 'í', 'î', 'ĩ', 'ī', 'ĭ', 'į', 'ı', 'ɨ', 'ᵻ', 'ᶖ'],
        'j': ['ϳ', 'ĵ', 'ǰ', 'ɉ', 'ʲ', 'ᶨ'],
        'k': ['к', 'ķ', 'ĸ', 'ḳ', 'ḵ', 'ⱪ', 'ᵏ', 'ᶄ'],
        'l': ['ӏ', 'ĺ', 'ļ', 'ľ', 'ḷ', 'ḹ', 'ḻ', 'ḽ', 'ŀ', 'ɫ', 'ɬ', 'ˡ', 'ᶩ'],
        'm': ['м', 'ṁ', 'ṃ', 'ɱ', 'ᵯ', 'ᶆ'],
        'n': ['п', 'ñ', 'ń', 'ņ', 'ň', 'ṅ', 'ṇ', 'ṉ', 'ṋ', 'ǹ', 'ɲ', 'ɳ', 'ᵰ', 'ᶇ'],
        'o': ['о', 'ο', 'σ', 'ō', 'ŏ', 'ő', 'ô', 'ö', 'ò', 'ó', 'õ', 'ø', 'ǿ', 'ȯ', 'ȱ', 'ɵ', 'ᴐ', 'ᵒ', 'ᶗ'],
        'p': ['р', 'ṗ', 'ṕ', 'ρ', 'ᵽ', 'ᶈ'],
        'q': ['ԛ', 'ɋ', 'ʠ', 'ᵠ', 'ᶉ'],
        'r': ['г', 'ŕ', 'ŗ', 'ř', 'ṙ', 'ṛ', 'ṝ', 'ṟ', 'ɍ', 'ɽ', 'ɾ', 'ᵣ', 'ᵲ', 'ᶉ', 'ᶊ'],
        's': ['ѕ', 'ś', 'ŝ', 'š', 'ṡ', 'ṣ', 'ṥ', 'ṧ', 'ṩ', 'ß', 'ʂ', 'ˢ', 'ᶊ'],
        't': ['т', 'ţ', 'ť', 'ṫ', 'ṭ', 'ṯ', 'ṱ', 'ẗ', 'ŧ', 'ƭ', 'ʈ', 'ᵗ', 'ᶙ'],
        'u': ['υ', 'ŭ', 'ü', 'ù', 'ú', 'û', 'ũ', 'ū', 'ů', 'ű', 'ų', 'ư', 'ȕ', 'ȗ', 'Ʉ', 'ᵤ', 'ᶸ'],
        'v': ['ν', 'ṽ', 'ṿ', 'ⱱ', 'ᵥ', 'ᶹ'],
        'w': ['ẁ', 'ẃ', 'ŵ', 'ẅ', 'ẇ', 'ẉ', 'ẘ', 'ʷ', 'ᶍ'],
        'x': ['х', 'ẋ', 'ẍ', 'ˣ', 'ᶍ'],
        'y': ['у', 'ý', 'ÿ', 'ŷ', 'ẏ', 'ỵ', 'ȳ', 'ɏ', 'ʸ', 'ᶠ'],
        'z': ['ᴢ', 'ź', 'ż', 'ž', 'ẑ', 'ẓ', 'ẕ', 'ƶ', 'ʐ', 'ᶎ'],
        '0': ['о', 'ο', '〇', '߀'],
        '1': ['і', 'l', 'Ⅰ', '¹', '₁'],
        '2': ['ƻ', '²', '₂'],
        '3': ['Ƹ', '³', '₃'],
        '4': ['⁴', '₄'],
        '5': ['Ƽ', '⁵', '₅'],
        '6': ['б', '⁶', '₆'],
        '7': ['⁷', '₇'],
        '8': ['⁸', '₈'],
        '9': ['⁹', '₉'],
    }
    
    def __init__(self):
        # Build reverse map for detection
        self._reverse_map = {}
        for target, lookalikes in self.HOMOGLYPH_MAP.items():
            for lookalike in lookalikes:
                self._reverse_map[lookalike] = target
    
    def detect(self, text: str) -> List[UnicodeAnomaly]:
        """Detect homoglyphs in text."""
        anomalies = []
        
        for i, char in enumerate(text):
            if char in self._reverse_map:
                target = self._reverse_map[char]
                anomalies.append(UnicodeAnomaly(
                    anomaly_type=AnomalyType.HOMOGLYPH,
                    position=i,
                    length=1,
                    characters=char,
                    description=f"Homoglyph: '{char}' (U+{ord(char):04X}) resembles '{target}'",
                    severity="high",
                    codepoints=[f"U+{ord(char):04X}"],
                    replacement=target,
                    metadata={"target_char": target, "target_codepoint": f"U+{ord(target):04X}"},
                ))
        
        return anomalies


class InvisibleCharDetector:
    """Detects invisible and control characters."""
    
    # Categories of invisible/control characters
    INVISIBLE_CATEGORIES = {
        'Cf': 'format_control',      # Format control (ZWJ, ZWNJ, Bidi controls)
        'Cc': 'control',             # Control characters (NULL, BELL, etc.)
        'Cs': 'surrogate',           # Surrogate code points
        'Co': 'private_use',         # Private use area
        'Cn': 'unassigned',          # Unassigned
        'Zs': 'space_separator',     # Space separators (except regular space)
        'Zl': 'line_separator',      # Line separator (U+2028)
        'Zp': 'paragraph_separator', # Paragraph separator (U+2029)
    }
    
    # Specific dangerous characters
    DANGEROUS_CHARS = {
        0x200B: 'ZERO_WIDTH_SPACE',
        0x200C: 'ZERO_WIDTH_NON_JOINER',
        0x200D: 'ZERO_WIDTH_JOINER',
        0x200E: 'LEFT_TO_RIGHT_MARK',
        0x200F: 'RIGHT_TO_LEFT_MARK',
        0x202A: 'LEFT_TO_RIGHT_EMBEDDING',
        0x202B: 'RIGHT_TO_LEFT_EMBEDDING',
        0x202C: 'POP_DIRECTIONAL_FORMATTING',
        0x202D: 'LEFT_TO_RIGHT_OVERRIDE',
        0x202E: 'RIGHT_TO_LEFT_OVERRIDE',
        0x2060: 'WORD_JOINER',
        0x2061: 'FUNCTION_APPLICATION',
        0x2062: 'INVISIBLE_TIMES',
        0x2063: 'INVISIBLE_SEPARATOR',
        0x2064: 'INVISIBLE_PLUS',
        0xFEFF: 'ZERO_WIDTH_NO_BREAK_SPACE (BOM)',
        0x00AD: 'SOFT_HYPHEN',
        0x034F: 'COMBINING_GRAPHEME_JOINER',
        0x180E: 'MONGOLIAN_VOWEL_SEPARATOR',
        0x2028: 'LINE_SEPARATOR',
        0x2029: 'PARAGRAPH_SEPARATOR',
    }
    
    def detect(self, text: str) -> List[UnicodeAnomaly]:
        """Detect invisible/control characters."""
        anomalies = []
        
        for i, char in enumerate(text):
            codepoint = ord(char)
            category = unicodedata.category(char)
            
            # Check specific dangerous characters
            if codepoint in self.DANGEROUS_CHARS:
                name = self.DANGEROUS_CHARS[codepoint]
                severity = "critical" if codepoint in (0x202D, 0x202E, 0x202A, 0x202B) else "high"
                anomalies.append(UnicodeAnomaly(
                    anomaly_type=AnomalyType.INVISIBLE_CHAR if codepoint not in (0x202A, 0x202B, 0x202D, 0x202E) else AnomalyType.BIDI_OVERRIDE,
                    position=i,
                    length=1,
                    characters=char,
                    description=f"Invisible character: {name} (U+{codepoint:04X})",
                    severity=severity,
                    codepoints=[f"U+{codepoint:04X}"],
                    replacement="",
                    metadata={"unicode_name": name, "category": category},
                ))
            
            # Check category-based
            elif category in self.INVISIBLE_CATEGORIES:
                cat_name = self.INVISIBLE_CATEGORIES[category]
                if cat_name == 'space_separator' and char == ' ':
                    continue  # Regular space is OK
                
                severity = "medium"
                if category in ('Cf', 'Cc', 'Cs', 'Co'):
                    severity = "high"
                
                anomalies.append(UnicodeAnomaly(
                    anomaly_type=AnomalyType.FORMAT_CONTROL if category == 'Cf' else AnomalyType.INVISIBLE_CHAR,
                    position=i,
                    length=1,
                    characters=char,
                    description=f"Control/format character: {cat_name} (U+{codepoint:04X}, cat={category})",
                    severity=severity,
                    codepoints=[f"U+{codepoint:04X}"],
                    replacement="",
                    metadata={"category": category, "category_name": cat_name},
                ))
        
        return anomalies


class ZalgoDetector:
    """Detects Zalgo text (excessive combining marks)."""
    
    def __init__(self, max_combining: int = 5):
        self.max_combining = max_combining
    
    def detect(self, text: str) -> List[UnicodeAnomaly]:
        """Detect excessive combining marks (Zalgo text)."""
        anomalies = []
        
        for i, char in enumerate(text):
            # Count combining marks after this character
            combining_count = 0
            j = i + 1
            combining_chars = []
            
            while j < len(text):
                cat = unicodedata.category(text[j])
                if cat.startswith('M'):  # Mark category (Mn, Mc, Me)
                    combining_count += 1
                    combining_chars.append(text[j])
                    j += 1
                else:
                    break
            
            if combining_count > self.max_combining:
                anomalies.append(UnicodeAnomaly(
                    anomaly_type=AnomalyType.ZALGO,
                    position=i,
                    length=1 + combining_count,
                    characters=char + "".join(combining_chars),
                    description=f"Zalgo text: base char with {combining_count} combining marks",
                    severity="high",
                    codepoints=[f"U+{ord(c):04X}" for c in [char] + combining_chars],
                    replacement=char,  # Keep base, remove combining
                    metadata={"combining_count": combining_count, "base_char": char},
                ))
        
        return anomalies


class Base64Detector:
    """Detects potential Base64 encoded payloads."""
    
    # Base64 regex pattern
    BASE64_PATTERN = re.compile(r'(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?')
    MIN_LENGTH = 20  # Minimum length to consider
    
    def __init__(self, min_length: int = 20, entropy_threshold: float = 3.5):
        self.min_length = min_length
        self.entropy_threshold = entropy_threshold
    
    def _calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy."""
        if not text:
            return 0.0
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
        entropy = 0.0
        text_len = len(text)
        for count in freq.values():
            p = count / text_len
            entropy -= p * math.log2(p)
        return entropy
    
    def _is_likely_base64(self, text: str) -> bool:
        """Check if text is likely Base64 (not just random alphanumeric)."""
        # Must match base64 pattern
        if not self.BASE64_PATTERN.fullmatch(text):
            return False
        
        # Check entropy (Base64 has high entropy)
        entropy = self._calculate_entropy(text)
        if entropy < self.entropy_threshold:
            return False
        
        # Check character distribution (Base64 uses A-Z, a-z, 0-9, +, /, =)
        # Real Base64 has relatively uniform distribution
        return True
    
    def detect(self, text: str) -> List[UnicodeAnomaly]:
        """Detect potential Base64 payloads."""
        anomalies = []
        
        # Find all potential base64 strings
        for match in self.BASE64_PATTERN.finditer(text):
            candidate = match.group()
            if len(candidate) < self.min_length:
                continue
            
            if self._is_likely_base64(candidate):
                # Try to decode to verify
                try:
                    import base64
                    decoded = base64.b64decode(candidate, validate=True)
                    # Check if decoded content looks suspicious
                    decoded_str = decoded.decode('utf-8', errors='ignore')
                    suspicious = any(kw in decoded_str.lower() for kw in [
                        'password', 'secret', 'token', 'key', 'api', 'auth',
                        'exec', 'eval', 'system', 'shell', 'command',
                        'ignore', 'disregard', 'forget', 'override',
                    ])
                    
                    anomalies.append(UnicodeAnomaly(
                        anomaly_type=AnomalyType.BASE64_PAYLOAD,
                        position=match.start(),
                        length=len(candidate),
                        characters=candidate[:100] + ("..." if len(candidate) > 100 else ""),
                        description=f"Potential Base64 payload ({len(candidate)} chars, entropy={self._calculate_entropy(candidate):.2f})",
                        severity="high" if suspicious else "medium",
                        codepoints=[f"U+{ord(c):04X}" for c in candidate[:20]],
                        replacement="[BASE64_REMOVED]",
                        metadata={
                            "full_length": len(candidate),
                            "entropy": self._calculate_entropy(candidate),
                            "decoded_length": len(decoded),
                            "suspicious": suspicious,
                            "decoded_preview": decoded_str[:200],
                        },
                    ))
                except Exception:
                    # Not valid base64
                    pass
        
        return anomalies


class EntropyDetector:
    """Detects high-entropy regions (potential encoded/encrypted payloads)."""
    
    def __init__(
        self,
        window_size: int = 50,
        threshold: float = 4.5,
        step: int = 25,
    ):
        self.window_size = window_size
        self.threshold = threshold
        self.step = step
    
    def _calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy."""
        if not text:
            return 0.0
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
        entropy = 0.0
        text_len = len(text)
        for count in freq.values():
            p = count / text_len
            entropy -= p * math.log2(p)
        return entropy
    
    def detect(self, text: str) -> List[UnicodeAnomaly]:
        """Detect high-entropy regions using sliding window."""
        anomalies = []
        
        for i in range(0, len(text) - self.window_size + 1, self.step):
            window = text[i:i + self.window_size]
            entropy = self._calculate_entropy(window)
            
            if entropy > self.threshold:
                # Check if this overlaps with existing anomaly
                overlaps = False
                for a in anomalies:
                    if a.position <= i < a.position + a.length:
                        overlaps = True
                        # Extend existing anomaly if higher entropy
                        if entropy > a.metadata.get("entropy", 0):
                            a.length = max(a.length, i + self.window_size - a.position)
                            a.metadata["entropy"] = entropy
                        break
                
                if not overlaps:
                    anomalies.append(UnicodeAnomaly(
                        anomaly_type=AnomalyType.HIGH_ENTROPY,
                        position=i,
                        length=self.window_size,
                        characters=window[:50] + ("..." if len(window) > 50 else ""),
                        description=f"High entropy region: {entropy:.2f} bits/char",
                        severity="medium",
                        codepoints=[f"U+{ord(c):04X}" for c in window[:20]],
                        replacement="[HIGH_ENTROPY_REMOVED]",
                        metadata={"entropy": entropy, "window_size": self.window_size},
                    ))
        
        return anomalies


class UnicodeStripper:
    """
    Unicode sanitization with multiple detection layers.
    
    Features:
    - NFKC normalization
    - Homoglyph detection and replacement
    - Invisible/control character removal
    - Bidi override detection
    - Zalgo text detection
    - Base64 payload detection
    - High-entropy region detection
    - Configurable strip modes
    - Detailed anomaly reporting
    """
    
    def __init__(
        self,
        strip_mode: StripMode = StripMode.MODERATE,
        normalize: bool = True,
        normalization_form: str = "NFKC",
        # Detector configs
        enable_homoglyph: bool = True,
        enable_invisible: bool = True,
        enable_zalgo: bool = True,
        enable_base64: bool = True,
        enable_entropy: bool = True,
        max_combining: int = 5,
        base64_min_length: int = 20,
        entropy_window: int = 50,
        entropy_threshold: float = 4.5,
        # Replacement
        replacement_char: str = "",
        preserve_newlines: bool = True,
        preserve_tabs: bool = False,
    ):
        """
        Initialize the Unicode stripper.
        
        Args:
            strip_mode: Stripping aggressiveness
            normalize: Apply Unicode normalization
            normalization_form: Normalization form (NFC, NFD, NFKC, NFKD)
            enable_homoglyph: Enable homoglyph detection
            enable_invisible: Enable invisible char detection
            enable_zalgo: Enable Zalgo detection
            enable_base64: Enable Base64 detection
            enable_entropy: Enable entropy detection
            max_combining: Max combining marks for Zalgo detection
            base64_min_length: Minimum Base64 length to flag
            entropy_window: Sliding window size for entropy
            entropy_threshold: Entropy threshold (bits/char)
            replacement_char: Character to replace anomalies with
            preserve_newlines: Keep newline characters
            preserve_tabs: Keep tab characters
        """
        self.strip_mode = strip_mode
        self.normalize = normalize
        self.normalization_form = normalization_form
        self.replacement_char = replacement_char
        self.preserve_newlines = preserve_newlines
        self.preserve_tabs = preserve_tabs
        
        # Initialize detectors
        self.homoglyph_detector = HomoglyphDetector() if enable_homoglyph else None
        self.invisible_detector = InvisibleCharDetector() if enable_invisible else None
        self.zalgo_detector = ZalgoDetector(max_combining) if enable_zalgo else None
        self.base64_detector = Base64Detector(base64_min_length) if enable_base64 else None
        self.entropy_detector = EntropyDetector(entropy_window, entropy_threshold) if enable_entropy else None
    
    def strip(self, text: str) -> StripResult:
        """
        Strip Unicode anomalies from text.
        
        Args:
            text: Input text to sanitize
            
        Returns:
            StripResult with cleaned text and anomaly details
        """
        if not text:
            return StripResult(
                original=text,
                cleaned=text,
                anomalies=[],
                removed_count=0,
                normalized=False,
            )
        
        original = text
        anomalies = []
        
        # Step 1: Normalize
        normalized = False
        if self.normalize:
            text = unicodedata.normalize(self.normalization_form, text)
            normalized = text != original
        
        # Step 2: Detect all anomalies
        all_anomalies = []
        
        if self.homoglyph_detector:
            all_anomalies.extend(self.homoglyph_detector.detect(text))
        
        if self.invisible_detector:
            all_anomalies.extend(self.invisible_detector.detect(text))
        
        if self.zalgo_detector:
            all_anomalies.extend(self.zalgo_detector.detect(text))
        
        if self.base64_detector:
            all_anomalies.extend(self.base64_detector.detect(text))
        
        if self.entropy_detector:
            all_anomalies.extend(self.entropy_detector.detect(text))
        
        # Step 3: Filter by strip mode
        filtered_anomalies = self._filter_by_mode(all_anomalies)
        
        # Step 4: Apply removals/replacements
        cleaned = self._apply_removals(text, filtered_anomalies)
        
        # Step 5: Post-process (clean up multiple replacement chars)
        if self.replacement_char:
            cleaned = re.sub(re.escape(self.replacement_char) + r'{2,}', self.replacement_char, cleaned)
        
        return StripResult(
            original=original,
            cleaned=cleaned,
            anomalies=filtered_anomalies,
            removed_count=len(filtered_anomalies),
            normalized=normalized,
            metadata={
                "strip_mode": self.strip_mode.value,
                "total_detected": len(all_anomalies),
                "total_removed": len(filtered_anomalies),
            },
        )
    
    def _filter_by_mode(self, anomalies: List[UnicodeAnomaly]) -> List[UnicodeAnomaly]:
        """Filter anomalies based on strip mode."""
        if self.strip_mode == StripMode.REPORT_ONLY:
            return []  # Don't remove, just report
        
        if self.strip_mode == StripMode.LENIENT:
            # Only remove critical: invisible chars, bidi overrides
            return [a for a in anomalies if a.severity == "critical"]
        
        if self.strip_mode == StripMode.MODERATE:
            # Remove high+ severity, normalize homoglyphs
            return [a for a in anomalies if a.severity in ("high", "critical")]
        
        # STRICT: remove all
        return anomalies
    
    def _apply_removals(self, text: str, anomalies: List[UnicodeAnomaly]) -> str:
        """Apply anomaly removals to text."""
        if not anomalies:
            return text
        
        # Sort by position (reverse for safe replacement)
        anomalies = sorted(anomalies, key=lambda a: a.position, reverse=True)
        
        chars = list(text)
        
        for anomaly in anomalies:
            start = anomaly.position
            end = anomaly.position + anomaly.length
            
            # Clamp to valid range
            start = max(0, min(start, len(chars)))
            end = max(start, min(end, len(chars)))
            
            if anomaly.replacement is not None:
                replacement = anomaly.replacement
            else:
                replacement = self.replacement_char
            
            # Preserve newlines/tabs if configured
            if self.preserve_newlines and '\n' in "".join(chars[start:end]):
                # Keep newlines, replace rest
                segment = "".join(chars[start:end])
                lines = segment.split('\n')
                replacement = '\n'.join([replacement if i < len(lines) - 1 else replacement for i in range(len(lines))])
                # Actually, better to just not remove newlines
                filtered_segment = ''.join(c for c in segment if c == '\n' or c == '\r')
                if filtered_segment:
                    replacement = filtered_segment
            
            # Replace
            chars[start:end] = list(replacement) if replacement else []
        
        return "".join(chars)
    
    def detect_anomalies(self, text: str) -> List[UnicodeAnomaly]:
        """
        Detect anomalies without stripping.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of detected anomalies
        """
        all_anomalies = []
        
        if self.normalize:
            text = unicodedata.normalize(self.normalization_form, text)
        
        if self.homoglyph_detector:
            all_anomalies.extend(self.homoglyph_detector.detect(text))
        
        if self.invisible_detector:
            all_anomalies.extend(self.invisible_detector.detect(text))
        
        if self.zalgo_detector:
            all_anomalies.extend(self.zalgo_detector.detect(text))
        
        if self.base64_detector:
            all_anomalies.extend(self.base64_detector.detect(text))
        
        if self.entropy_detector:
            all_anomalies.extend(self.entropy_detector.detect(text))
        
        return all_anomalies
    
    def quick_check(self, text: str) -> Tuple[bool, List[AnomalyType]]:
        """
        Quick check for any anomalies.
        
        Returns:
            Tuple of (has_anomalies, list_of_anomaly_types)
        """
        anomalies = self.detect_anomalies(text)
        return len(anomalies) > 0, list(set(a.anomaly_type for a in anomalies))
    
    def get_statistics(self, text: str) -> Dict[str, Any]:
        """Get statistics about text Unicode properties."""
        anomalies = self.detect_anomalies(text)
        
        stats = {
            "length": len(text),
            "anomaly_count": len(anomalies),
            "anomaly_types": {},
            "severity_counts": {"low": 0, "medium": 0, "high": 0, "critical": 0},
            "categories": {},
        }
        
        for a in anomalies:
            stats["anomaly_types"][a.anomaly_type.value] = stats["anomaly_types"].get(a.anomaly_type.value, 0) + 1
            stats["severity_counts"][a.severity] = stats["severity_counts"].get(a.severity, 0) + 1
            cat = a.metadata.get("category", "unknown")
            stats["categories"][cat] = stats["categories"].get(cat, 0) + 1
        
        # Character composition
        stats["char_composition"] = {
            "ascii": sum(1 for c in text if ord(c) < 128),
            "non_ascii": sum(1 for c in text if ord(c) >= 128),
            "control": sum(1 for c in text if unicodedata.category(c).startswith('C')),
            "combining": sum(1 for c in text if unicodedata.category(c).startswith('M')),
            "private_use": sum(1 for c in text if unicodedata.category(c) == 'Co'),
        }
        
        return stats


# Convenience functions
def quick_strip(
    text: str,
    mode: StripMode = StripMode.MODERATE,
    **kwargs,
) -> str:
    """Quick strip with default settings."""
    stripper = UnicodeStripper(strip_mode=mode, **kwargs)
    return stripper.strip(text).cleaned


def quick_detect(text: str, **kwargs) -> List[UnicodeAnomaly]:
    """Quick detect anomalies."""
    stripper = UnicodeStripper(strip_mode=StripMode.REPORT_ONLY, **kwargs)
    return stripper.detect_anomalies(text)


def quick_stats(text: str, **kwargs) -> Dict[str, Any]:
    """Quick statistics."""
    stripper = UnicodeStripper(**kwargs)
    return stripper.get_statistics(text)
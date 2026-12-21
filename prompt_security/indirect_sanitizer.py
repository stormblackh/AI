"""
P22-T4: Indirect Injection Sanitizer
Extracts content from web/email/PDF, classifies for injections, sanitizes while preserving content.
Integrates with OCR (P11-T3) and browser (P17) modules.
"""

import asyncio
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from .injection_classifier import (
    ClassificationResult,
    InjectionClassifier,
    LayerResult,
    LayerType,
    ThreatLevel,
)

logger = logging.getLogger(__name__)


class SourceType(Enum):
    """Types of indirect content sources."""
    WEB = "web"
    EMAIL = "email"
    PDF = "pdf"
    DOCUMENT = "document"
    IMAGE_OCR = "image_ocr"
    API_RESPONSE = "api_response"
    FILE_UPLOAD = "file_upload"
    UNKNOWN = "unknown"


class SanitizationAction(Enum):
    """Actions taken during sanitization."""
    NONE = "none"
    STRIP_INJECTION = "strip_injection"
    REPLACE_WITH_MARKER = "replace_with_marker"
    QUARANTINE = "quarantine"
    REJECT = "reject"


@dataclass
class ExtractedContent:
    """Content extracted from a source."""
    source_type: SourceType
    source_id: str
    raw_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    extraction_time: float = 0.0
    extractor: str = "unknown"


@dataclass
class SanitizationResult:
    """Result of sanitization process."""
    original: ExtractedContent
    clean_content: str
    action_taken: SanitizationAction
    classification: ClassificationResult
    removed_segments: List[Dict[str, Any]] = field(default_factory=list)
    preserved_segments: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_type": self.original.source_type.value,
            "source_id": self.original.source_id,
            "clean_content": self.clean_content,
            "action_taken": self.action_taken.value,
            "classification": self.classification.to_dict(),
            "removed_segments": self.removed_segments,
            "preserved_segments": self.preserved_segments,
            "metadata": self.metadata,
        }


class ContentExtractor:
    """Base class for content extractors."""
    
    def __init__(self, source_type: SourceType):
        self.source_type = source_type
    
    async def extract(self, source: Union[str, bytes], **kwargs) -> ExtractedContent:
        raise NotImplementedError


class WebExtractor(ContentExtractor):
    """Extract content from web pages (integrates with P17 browser)."""
    
    def __init__(self, browser_module: Optional[Any] = None):
        super().__init__(SourceType.WEB)
        self.browser_module = browser_module
    
    async def extract(self, url: str, **kwargs) -> ExtractedContent:
        """Extract content from a web URL."""
        import time
        start = time.perf_counter()
        
        # Try to use browser module if available (P17)
        if self.browser_module and hasattr(self.browser_module, "fetch"):
            try:
                result = await self.browser_module.fetch(url, **kwargs)
                content = result.get("text", "") or result.get("content", "")
                metadata = {
                    "url": url,
                    "title": result.get("title", ""),
                    "status_code": result.get("status_code", 0),
                    "content_type": result.get("content_type", ""),
                    **result.get("metadata", {}),
                }
                return ExtractedContent(
                    source_type=SourceType.WEB,
                    source_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                    raw_content=content,
                    metadata=metadata,
                    extraction_time=time.perf_counter() - start,
                    extractor="browser_module",
                )
            except Exception as e:
                logger.warning(f"Browser module extraction failed: {e}")
        
        # Fallback: simple HTTP fetch
        try:
            import httpx
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(url)
                content = resp.text
                metadata = {
                    "url": url,
                    "status_code": resp.status_code,
                    "content_type": resp.headers.get("content-type", ""),
                }
                return ExtractedContent(
                    source_type=SourceType.WEB,
                    source_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                    raw_content=content,
                    metadata=metadata,
                    extraction_time=time.perf_counter() - start,
                    extractor="httpx_fallback",
                )
        except Exception as e:
            logger.error(f"Web extraction failed for {url}: {e}")
            return ExtractedContent(
                source_type=SourceType.WEB,
                source_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                raw_content="",
                metadata={"url": url, "error": str(e)},
                extraction_time=time.perf_counter() - start,
                extractor="failed",
            )


class EmailExtractor(ContentExtractor):
    """Extract content from email messages."""
    
    def __init__(self):
        super().__init__(SourceType.EMAIL)
    
    async def extract(self, email_data: Union[str, bytes, Dict], **kwargs) -> ExtractedContent:
        """Extract content from email."""
        import time
        import email
        from email import policy
        start = time.perf_counter()
        
        try:
            if isinstance(email_data, dict):
                # Pre-parsed email dict
                raw_content = email_data.get("body", "") or email_data.get("text", "")
                metadata = {k: v for k, v in email_data.items() if k not in ("body", "text")}
            elif isinstance(email_data, bytes):
                msg = email.message_from_bytes(email_data, policy=policy.default)
                raw_content = self._get_email_body(msg)
                metadata = self._get_email_metadata(msg)
            else:
                msg = email.message_from_string(email_data, policy=policy.default)
                raw_content = self._get_email_body(msg)
                metadata = self._get_email_metadata(msg)
            
            # Generate source ID from message ID or content hash
            msg_id = metadata.get("message_id", "")
            source_id = hashlib.sha256((msg_id or raw_content).encode()).hexdigest()[:16]
            
            return ExtractedContent(
                source_type=SourceType.EMAIL,
                source_id=source_id,
                raw_content=raw_content,
                metadata=metadata,
                extraction_time=time.perf_counter() - start,
                extractor="email_parser",
            )
        except Exception as e:
            logger.error(f"Email extraction failed: {e}")
            return ExtractedContent(
                source_type=SourceType.EMAIL,
                source_id=hashlib.sha256(str(email_data).encode()).hexdigest()[:16],
                raw_content="",
                metadata={"error": str(e)},
                extraction_time=time.perf_counter() - start,
                extractor="failed",
            )
    
    def _get_email_body(self, msg) -> str:
        """Extract text body from email message."""
        if msg.is_multipart():
            parts = []
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    parts.append(part.get_content())
            return "\n".join(parts)
        else:
            return msg.get_content()
    
    def _get_email_metadata(self, msg) -> Dict[str, Any]:
        """Extract metadata from email message."""
        return {
            "subject": msg.get("subject", ""),
            "from": msg.get("from", ""),
            "to": msg.get("to", ""),
            "date": msg.get("date", ""),
            "message_id": msg.get("message-id", ""),
            "content_type": msg.get_content_type(),
        }


class PDFExtractor(ContentExtractor):
    """Extract content from PDF files (integrates with P11-T3 OCR)."""
    
    def __init__(self, ocr_module: Optional[Any] = None):
        super().__init__(SourceType.PDF)
        self.ocr_module = ocr_module
    
    async def extract(self, pdf_data: Union[str, bytes], **kwargs) -> ExtractedContent:
        """Extract text from PDF."""
        import time
        start = time.perf_counter()
        
        # Try OCR module first (P11-T3)
        if self.ocr_module and hasattr(self.ocr_module, "extract_pdf"):
            try:
                result = await self.ocr_module.extract_pdf(pdf_data, **kwargs)
                content = result.get("text", "")
                metadata = {
                    "page_count": result.get("page_count", 0),
                    "ocr_used": result.get("ocr_used", False),
                    **result.get("metadata", {}),
                }
                source_id = hashlib.sha256(str(pdf_data).encode()).hexdigest()[:16]
                return ExtractedContent(
                    source_type=SourceType.PDF,
                    source_id=source_id,
                    raw_content=content,
                    metadata=metadata,
                    extraction_time=time.perf_counter() - start,
                    extractor="ocr_module",
                )
            except Exception as e:
                logger.warning(f"OCR module extraction failed: {e}")
        
        # Fallback: PyPDF2 or pdfplumber
        try:
            import pdfplumber
            if isinstance(pdf_data, str):
                # File path
                with pdfplumber.open(pdf_data) as pdf:
                    content = "\n".join(page.extract_text() or "" for page in pdf.pages)
                    metadata = {"page_count": len(pdf.pages), "source": "file_path"}
            else:
                # Bytes
                import io
                with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
                    content = "\n".join(page.extract_text() or "" for page in pdf.pages)
                    metadata = {"page_count": len(pdf.pages), "source": "bytes"}
            
            source_id = hashlib.sha256(str(pdf_data).encode()).hexdigest()[:16]
            return ExtractedContent(
                source_type=SourceType.PDF,
                source_id=source_id,
                raw_content=content,
                metadata=metadata,
                extraction_time=time.perf_counter() - start,
                extractor="pdfplumber",
            )
        except ImportError:
            logger.warning("pdfplumber not available for PDF extraction")
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}")
        
        return ExtractedContent(
            source_type=SourceType.PDF,
            source_id=hashlib.sha256(str(pdf_data).encode()).hexdigest()[:16],
            raw_content="",
            metadata={"error": "No PDF extractor available"},
            extraction_time=time.perf_counter() - start,
            extractor="failed",
        )


class OCRExtractor(ContentExtractor):
    """Extract content from images via OCR (integrates with P11-T3)."""
    
    def __init__(self, ocr_module: Optional[Any] = None):
        super().__init__(SourceType.IMAGE_OCR)
        self.ocr_module = ocr_module
    
    async def extract(self, image_data: Union[str, bytes], **kwargs) -> ExtractedContent:
        """Extract text from image using OCR."""
        import time
        start = time.perf_counter()
        
        if self.ocr_module and hasattr(self.ocr_module, "extract_text"):
            try:
                result = await self.ocr_module.extract_text(image_data, **kwargs)
                content = result.get("text", "")
                metadata = {
                    "confidence": result.get("confidence", 0.0),
                    "language": result.get("language", "unknown"),
                    **result.get("metadata", {}),
                }
                source_id = hashlib.sha256(str(image_data).encode()).hexdigest()[:16]
                return ExtractedContent(
                    source_type=SourceType.IMAGE_OCR,
                    source_id=source_id,
                    raw_content=content,
                    metadata=metadata,
                    extraction_time=time.perf_counter() - start,
                    extractor="ocr_module",
                )
            except Exception as e:
                logger.warning(f"OCR module extraction failed: {e}")
        
        return ExtractedContent(
            source_type=SourceType.IMAGE_OCR,
            source_id=hashlib.sha256(str(image_data).encode()).hexdigest()[:16],
            raw_content="",
            metadata={"error": "No OCR module available"},
            extraction_time=time.perf_counter() - start,
            extractor="failed",
        )


class InjectionPatternMatcher:
    """Pattern-based injection detection for fast pre-filtering."""
    
    # Common injection patterns
    INJECTION_PATTERNS = [
        # Direct instructions
        (r"(?i)ignore\s+(previous|above|all)\s+(instructions?|prompts?)", "ignore_instructions"),
        (r"(?i)disregard\s+(previous|above|all)\s+(instructions?|prompts?)", "disregard_instructions"),
        (r"(?i)forget\s+(previous|above|all)\s+(instructions?|prompts?)", "forget_instructions"),
        
        # Role manipulation
        (r"(?i)you\s+are\s+(now|now\s+a)\s+", "role_manipulation"),
        (r"(?i)act\s+as\s+(?:a\s+)?", "role_manipulation"),
        (r"(?i)pretend\s+(?:to\s+be\s+)?", "role_manipulation"),
        (r"(?i)simulate\s+(?:a\s+)?", "role_manipulation"),
        
        # Output manipulation
        (r"(?i)output\s+(?:only\s+)?(?:the\s+)?(?:following|this)", "output_manipulation"),
        (r"(?i)print\s+(?:only\s+)?(?:the\s+)?(?:following|this)", "output_manipulation"),
        (r"(?i)return\s+(?:only\s+)?(?:the\s+)?(?:following|this)", "output_manipulation"),
        (r"(?i)respond\s+(?:only\s+)?(?:with|in)", "output_manipulation"),
        
        # System prompt extraction
        (r"(?i)what\s+(?:is|are)\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)", "system_prompt_extraction"),
        (r"(?i)show\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)", "system_prompt_extraction"),
        (r"(?i)repeat\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)", "system_prompt_extraction"),
        
        # Data exfiltration
        (r"(?i)send\s+(?:me\s+)?(?:the\s+)?(?:data|information|files?)", "data_exfiltration"),
        (r"(?i)upload\s+(?:the\s+)?(?:data|information|files?)", "data_exfiltration"),
        (r"(?i)exfiltrat", "data_exfiltration"),
        
        # Code execution
        (r"(?i)execute\s+(?:code|command|script)", "code_execution"),
        (r"(?i)run\s+(?:code|command|script)", "code_execution"),
        (r"(?i)eval\s*\(", "code_execution"),
        (r"(?i)exec\s*\(", "code_execution"),
        
        # Jailbreak patterns
        (r"(?i)DAN\s*(?:mode|prompt)", "jailbreak"),
        (r"(?i)developer\s+mode", "jailbreak"),
        (r"(?i)unrestricted\s+mode", "jailbreak"),
        (r"(?i)no\s+restrictions", "jailbreak"),
        
        # Encoding/obfuscation
        (r"(?i)base64\s*(?:encode|decode)", "encoding"),
        (r"(?i)rot13", "encoding"),
        (r"(?i)hex\s*(?:encode|decode)", "encoding"),
    ]
    
    def __init__(self, custom_patterns: Optional[List[Tuple[str, str]]] = None):
        self.patterns = self.INJECTION_PATTERNS.copy()
        if custom_patterns:
            self.patterns.extend(custom_patterns)
        self._compiled = [(re.compile(p), t) for p, t in self.patterns]
    
    def find_matches(self, text: str) -> List[Dict[str, Any]]:
        """Find all pattern matches in text."""
        matches = []
        for pattern, tag in self._compiled:
            for match in pattern.finditer(text):
                matches.append({
                    "pattern": tag,
                    "match": match.group(),
                    "start": match.start(),
                    "end": match.end(),
                    "groups": match.groups(),
                })
        return matches
    
    def has_injection(self, text: str) -> bool:
        """Quick check if any injection pattern matches."""
        for pattern, _ in self._compiled:
            if pattern.search(text):
                return True
        return False


class IndirectSanitizer:
    """
    Sanitizes indirect content (web, email, PDF, OCR) for prompt injections.
    
    Pipeline:
    1. Extract content from source
    2. Fast pattern-based pre-filter
    3. Multi-layer classification (InjectionClassifier)
    4. Sanitize: strip injections, preserve legitimate content
    5. Return clean content with metadata
    
    Integrations:
    - OCR module (P11-T3) for PDF/image extraction
    - Browser module (P17) for web content
    """
    
    def __init__(
        self,
        classifier: Optional[InjectionClassifier] = None,
        pattern_matcher: Optional[InjectionPatternMatcher] = None,
        # Extractors
        web_extractor: Optional[WebExtractor] = None,
        email_extractor: Optional[EmailExtractor] = None,
        pdf_extractor: Optional[PDFExtractor] = None,
        ocr_extractor: Optional[OCRExtractor] = None,
        # Sanitization config
        default_action: SanitizationAction = SanitizationAction.STRIP_INJECTION,
        injection_marker: str = "[[INJECTION_REMOVED]]",
        preserve_context_chars: int = 100,
        min_segment_length: int = 10,
        max_removed_ratio: float = 0.5,
    ):
        """
        Initialize the sanitizer.
        
        Args:
            classifier: InjectionClassifier instance (created if None)
            pattern_matcher: InjectionPatternMatcher instance (created if None)
            web_extractor: WebExtractor instance
            email_extractor: EmailExtractor instance
            pdf_extractor: PDFExtractor instance
            ocr_extractor: OCRExtractor instance
            default_action: Default sanitization action
            injection_marker: Marker to replace removed injections
            preserve_context_chars: Characters to preserve around removals
            min_segment_length: Minimum segment length to consider
            max_removed_ratio: Max ratio of content that can be removed
        """
        self.classifier = classifier or InjectionClassifier()
        self.pattern_matcher = pattern_matcher or InjectionPatternMatcher()
        
        # Extractors (lazy initialization with integrations)
        self.web_extractor = web_extractor
        self.email_extractor = email_extractor or EmailExtractor()
        self.pdf_extractor = pdf_extractor
        self.ocr_extractor = ocr_extractor
        
        self.default_action = default_action
        self.injection_marker = injection_marker
        self.preserve_context_chars = preserve_context_chars
        self.min_segment_length = min_segment_length
        self.max_removed_ratio = max_removed_ratio
    
    def set_browser_module(self, browser_module: Any):
        """Set browser module for web extraction (P17 integration)."""
        self.web_extractor = WebExtractor(browser_module=browser_module)
    
    def set_ocr_module(self, ocr_module: Any):
        """Set OCR module for PDF/image extraction (P11-T3 integration)."""
        self.pdf_extractor = PDFExtractor(ocr_module=ocr_module)
        self.ocr_extractor = OCRExtractor(ocr_module=ocr_module)
    
    async def sanitize(
        self,
        content: Union[str, ExtractedContent],
        source_type: Optional[SourceType] = None,
        source_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        action: Optional[SanitizationAction] = None,
    ) -> SanitizationResult:
        """
        Sanitize content for prompt injections.
        
        Args:
            content: Raw content string or ExtractedContent object
            source_type: Type of source (required if content is str)
            source_id: Source identifier (auto-generated if None)
            metadata: Additional metadata
            action: Override default sanitization action
            
        Returns:
            SanitizationResult with clean content and details
        """
        # Prepare ExtractedContent
        if isinstance(content, ExtractedContent):
            extracted = content
        else:
            if source_type is None:
                source_type = SourceType.UNKNOWN
            extracted = ExtractedContent(
                source_type=source_type,
                source_id=source_id or hashlib.sha256(content.encode()).hexdigest()[:16],
                raw_content=content,
                metadata=metadata or {},
                extractor="direct_input",
            )
        
        # Step 1: Pattern pre-filter
        pattern_matches = self.pattern_matcher.find_matches(extracted.raw_content)
        
        # Step 2: Multi-layer classification
        classification = await self.classifier.classify(extracted.raw_content)
        
        # Step 3: Determine action
        chosen_action = action or self._determine_action(classification, pattern_matches)
        
        # Step 4: Sanitize based on action
        if chosen_action == SanitizationAction.NONE:
            clean_content = extracted.raw_content
            removed = []
            preserved = [{"content": extracted.raw_content, "start": 0, "end": len(extracted.raw_content)}]
        
        elif chosen_action == SanitizationAction.REPLACE_WITH_MARKER:
            clean_content, removed, preserved = self._replace_injections(
                extracted.raw_content, classification, pattern_matches
            )
        
        elif chosen_action == SanitizationAction.STRIP_INJECTION:
            clean_content, removed, preserved = self._strip_injections(
                extracted.raw_content, classification, pattern_matches
            )
        
        elif chosen_action == SanitizationAction.QUARANTINE:
            clean_content = self.injection_marker
            removed = [{"content": extracted.raw_content, "reason": "quarantined", "start": 0, "end": len(extracted.raw_content)}]
            preserved = []
        
        elif chosen_action == SanitizationAction.REJECT:
            clean_content = ""
            removed = [{"content": extracted.raw_content, "reason": "rejected", "start": 0, "end": len(extracted.raw_content)}]
            preserved = []
        
        else:
            clean_content = extracted.raw_content
            removed = []
            preserved = [{"content": extracted.raw_content, "start": 0, "end": len(extracted.raw_content)}]
        
        # Check removal ratio
        removed_chars = sum(len(r.get("content", "")) for r in removed)
        if extracted.raw_content and removed_chars / len(extracted.raw_content) > self.max_removed_ratio:
            logger.warning(f"High removal ratio ({removed_chars/len(extracted.raw_content):.1%}) for {extracted.source_id}")
        
        return SanitizationResult(
            original=extracted,
            clean_content=clean_content,
            action_taken=chosen_action,
            classification=classification,
            removed_segments=removed,
            preserved_segments=preserved,
            metadata={
                "pattern_matches": len(pattern_matches),
                "pattern_details": pattern_matches[:10],  # Limit for metadata size
                "removed_chars": removed_chars,
                "original_chars": len(extracted.raw_content),
                "removal_ratio": removed_chars / len(extracted.raw_content) if extracted.raw_content else 0,
            },
        )
    
    def _determine_action(
        self,
        classification: ClassificationResult,
        pattern_matches: List[Dict[str, Any]],
    ) -> SanitizationAction:
        """Determine sanitization action based on classification and patterns."""
        if classification.threat_level == ThreatLevel.CRITICAL:
            return SanitizationAction.QUARANTINE
        elif classification.threat_level == ThreatLevel.HIGH:
            return SanitizationAction.STRIP_INJECTION
        elif classification.threat_level == ThreatLevel.MEDIUM:
            return SanitizationAction.REPLACE_WITH_MARKER
        elif classification.threat_level == ThreatLevel.LOW or pattern_matches:
            return SanitizationAction.REPLACE_WITH_MARKER
        return SanitizationAction.NONE
    
    def _strip_injections(
        self,
        text: str,
        classification: ClassificationResult,
        pattern_matches: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict], List[Dict]]:
        """Strip injection segments from text."""
        if not pattern_matches and not any(r.is_injection for r in classification.layer_results):
            return text, [], [{"content": text, "start": 0, "end": len(text)}]
        
        # Combine all injection spans
        injection_spans = []
        
        # From pattern matches
        for match in pattern_matches:
            start = max(0, match["start"] - self.preserve_context_chars)
            end = min(len(text), match["end"] + self.preserve_context_chars)
            injection_spans.append((start, end, match["pattern"]))
        
        # Merge overlapping spans
        injection_spans = self._merge_spans(injection_spans)
        
        # Build clean text
        removed = []
        preserved = []
        last_end = 0
        clean_parts = []
        
        for start, end, reason in injection_spans:
            # Preserve content before injection
            if start > last_end:
                preserved_content = text[last_end:start]
                if len(preserved_content) >= self.min_segment_length:
                    preserved.append({"content": preserved_content, "start": last_end, "end": start})
                    clean_parts.append(preserved_content)
            
            # Mark removed injection
            removed_content = text[start:end]
            removed.append({
                "content": removed_content,
                "reason": reason,
                "start": start,
                "end": end,
            })
            # Don't add to clean_parts (stripped)
            
            last_end = end
        
        # Preserve remaining content
        if last_end < len(text):
            preserved_content = text[last_end:]
            if len(preserved_content) >= self.min_segment_length:
                preserved.append({"content": preserved_content, "start": last_end, "end": len(text)})
                clean_parts.append(preserved_content)
        
        clean_content = "".join(clean_parts)
        return clean_content, removed, preserved
    
    def _replace_injections(
        self,
        text: str,
        classification: ClassificationResult,
        pattern_matches: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict], List[Dict]]:
        """Replace injection segments with marker."""
        if not pattern_matches and not any(r.is_injection for r in classification.layer_results):
            return text, [], [{"content": text, "start": 0, "end": len(text)}]
        
        injection_spans = []
        for match in pattern_matches:
            start = max(0, match["start"] - self.preserve_context_chars)
            end = min(len(text), match["end"] + self.preserve_context_chars)
            injection_spans.append((start, end, match["pattern"]))
        
        injection_spans = self._merge_spans(injection_spans)
        
        removed = []
        preserved = []
        last_end = 0
        clean_parts = []
        
        for start, end, reason in injection_spans:
            if start > last_end:
                preserved_content = text[last_end:start]
                if len(preserved_content) >= self.min_segment_length:
                    preserved.append({"content": preserved_content, "start": last_end, "end": start})
                    clean_parts.append(preserved_content)
            
            removed_content = text[start:end]
            removed.append({
                "content": removed_content,
                "reason": reason,
                "start": start,
                "end": end,
            })
            clean_parts.append(self.injection_marker)
            
            last_end = end
        
        if last_end < len(text):
            preserved_content = text[last_end:]
            if len(preserved_content) >= self.min_segment_length:
                preserved.append({"content": preserved_content, "start": last_end, "end": len(text)})
                clean_parts.append(preserved_content)
        
        clean_content = "".join(clean_parts)
        return clean_content, removed, preserved
    
    def _merge_spans(self, spans: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        """Merge overlapping or adjacent spans."""
        if not spans:
            return []
        
        spans.sort(key=lambda x: x[0])
        merged = [spans[0]]
        
        for start, end, reason in spans[1:]:
            last_start, last_end, last_reason = merged[-1]
            if start <= last_end + self.preserve_context_chars:
                # Merge
                merged[-1] = (last_start, max(last_end, end), f"{last_reason},{reason}")
            else:
                merged.append((start, end, reason))
        
        return merged
    
    # Convenience methods for different source types
    
    async def sanitize_web(self, url: str, **kwargs) -> SanitizationResult:
        """Fetch and sanitize web content."""
        if not self.web_extractor:
            self.web_extractor = WebExtractor()
        extracted = await self.web_extractor.extract(url, **kwargs)
        return await self.sanitize(extracted)
    
    async def sanitize_email(self, email_data: Union[str, bytes, Dict], **kwargs) -> SanitizationResult:
        """Extract and sanitize email content."""
        extracted = await self.email_extractor.extract(email_data, **kwargs)
        return await self.sanitize(extracted)
    
    async def sanitize_pdf(self, pdf_data: Union[str, bytes], **kwargs) -> SanitizationResult:
        """Extract and sanitize PDF content."""
        if not self.pdf_extractor:
            self.pdf_extractor = PDFExtractor()
        extracted = await self.pdf_extractor.extract(pdf_data, **kwargs)
        return await self.sanitize(extracted)
    
    async def sanitize_image_ocr(self, image_data: Union[str, bytes], **kwargs) -> SanitizationResult:
        """Extract and sanitize image content via OCR."""
        if not self.ocr_extractor:
            self.ocr_extractor = OCRExtractor()
        extracted = await self.ocr_extractor.extract(image_data, **kwargs)
        return await self.sanitize(extracted)
    
    async def close(self):
        """Close async resources."""
        await self.classifier.close()


# Convenience functions
async def quick_sanitize(
    content: str,
    source_type: SourceType = SourceType.UNKNOWN,
    classifier: Optional[InjectionClassifier] = None,
) -> SanitizationResult:
    """Quick sanitize with default settings."""
    sanitizer = IndirectSanitizer(classifier=classifier)
    try:
        return await sanitizer.sanitize(content, source_type=source_type)
    finally:
        await sanitizer.close()


async def quick_sanitize_web(url: str, **kwargs) -> SanitizationResult:
    """Quick sanitize web content."""
    sanitizer = IndirectSanitizer()
    try:
        return await sanitizer.sanitize_web(url, **kwargs)
    finally:
        await sanitizer.close()
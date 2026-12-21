"""
P22-T1: Instruction-Data Separation & Marking
Provides cryptographic boundaries and delimiters to separate instructions from data.
"""

import hashlib
import hmac
import json
import secrets
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union


class DelimiterStyle(Enum):
    """Supported delimiter styles for marking sections."""
    XML = "xml"
    MARKDOWN = "markdown"
    JSON = "json"
    CUSTOM = "custom"


@dataclass
class SectionBoundary:
    """Represents a cryptographically signed section boundary."""
    section_id: str
    section_type: str  # "instruction" or "data"
    content_hash: str
    hmac_signature: str
    delimiter_style: DelimiterStyle
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedResult:
    """Result of parsing mixed content into separated sections."""
    instructions: List[str]
    data: List[str]
    boundaries: List[SectionBoundary]
    raw_sections: List[Dict[str, Any]]


class InstructionDataSeparator:
    """
    Separates and marks instructions vs data with cryptographic boundaries.
    
    Features:
    - Multiple delimiter styles (XML, Markdown, JSON)
    - HMAC-signed section boundaries for tamper detection
    - Content hashing for integrity verification
    - Round-trip parse/wrap compatibility
    """
    
    DEFAULT_HMAC_KEY_LENGTH = 32
    DEFAULT_DELIMITER_STYLE = DelimiterStyle.XML
    
    def __init__(
        self,
        hmac_key: Optional[bytes] = None,
        delimiter_style: DelimiterStyle = DEFAULT_DELIMITER_STYLE,
        custom_delimiters: Optional[Dict[str, Tuple[str, str]]] = None,
    ):
        """
        Initialize the separator.
        
        Args:
            hmac_key: Secret key for HMAC signing (auto-generated if None)
            delimiter_style: Style of delimiters to use
            custom_delimiters: Custom delimiter pairs for CUSTOM style
        """
        self.hmac_key = hmac_key or secrets.token_bytes(self.DEFAULT_HMAC_KEY_LENGTH)
        self.delimiter_style = delimiter_style
        self.custom_delimiters = custom_delimiters or {}
        self._boundary_registry: Dict[str, SectionBoundary] = {}
    
    def _get_delimiters(self, section_type: str) -> Tuple[str, str]:
        """Get opening/closing delimiters for a section type."""
        if self.delimiter_style == DelimiterStyle.XML:
            return f"<{section_type}>", f"</{section_type}>"
        elif self.delimiter_style == DelimiterStyle.MARKDOWN:
            return f"```{section_type}\n", "\n```"
        elif self.delimiter_style == DelimiterStyle.JSON:
            return f'{{"{section_type}": "', '"}}'
        elif self.delimiter_style == DelimiterStyle.CUSTOM:
            return self.custom_delimiters.get(section_type, (f"[{section_type}]", f"[/{section_type}]"))
        return f"[{section_type}]", f"[/{section_type}]"
    
    def _compute_content_hash(self, content: str) -> str:
        """Compute SHA-256 hash of content."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    
    def _sign_boundary(self, section_id: str, section_type: str, content_hash: str) -> str:
        """Create HMAC signature for a section boundary."""
        message = f"{section_id}:{section_type}:{content_hash}".encode("utf-8")
        return hmac.new(self.hmac_key, message, hashlib.sha256).hexdigest()
    
    def _verify_boundary(self, boundary: SectionBoundary) -> bool:
        """Verify HMAC signature of a section boundary."""
        expected = self._sign_boundary(
            boundary.section_id,
            boundary.section_type,
            boundary.content_hash
        )
        return hmac.compare_digest(boundary.hmac_signature, expected)
    
    def wrap_instruction(self, instruction: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Wrap an instruction with delimiters and cryptographic boundary.
        
        Args:
            instruction: The instruction text to wrap
            metadata: Optional metadata to embed
            
        Returns:
            Marked instruction string with delimiters and boundary
        """
        section_id = str(uuid.uuid4())[:8]
        content_hash = self._compute_content_hash(instruction)
        hmac_sig = self._sign_boundary(section_id, "instruction", content_hash)
        
        open_delim, close_delim = self._get_delimiters("instruction")
        
        boundary = SectionBoundary(
            section_id=section_id,
            section_type="instruction",
            content_hash=content_hash,
            hmac_signature=hmac_sig,
            delimiter_style=self.delimiter_style,
            metadata=metadata or {},
        )
        self._boundary_registry[section_id] = boundary
        
        # Embed boundary info as comment/attribute
        boundary_json = json.dumps({
            "id": section_id,
            "hash": content_hash,
            "sig": hmac_sig,
            "meta": metadata or {}
        }, separators=(",", ":"))
        
        if self.delimiter_style == DelimiterStyle.XML:
            return f'{open_delim} data-boundary="{boundary_json}">{instruction}{close_delim}'
        elif self.delimiter_style == DelimiterStyle.MARKDOWN:
            return f"{open_delim}<!-- boundary: {boundary_json} -->{instruction}{close_delim}"
        else:
            return f"{open_delim}{instruction}{close_delim}<!-- {boundary_json} -->"
    
    def wrap_data(self, data: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Wrap data with delimiters and cryptographic boundary.
        
        Args:
            data: The data text to wrap
            metadata: Optional metadata to embed
            
        Returns:
            Marked data string with delimiters and boundary
        """
        section_id = str(uuid.uuid4())[:8]
        content_hash = self._compute_content_hash(data)
        hmac_sig = self._sign_boundary(section_id, "data", content_hash)
        
        open_delim, close_delim = self._get_delimiters("data")
        
        boundary = SectionBoundary(
            section_id=section_id,
            section_type="data",
            content_hash=content_hash,
            hmac_signature=hmac_sig,
            delimiter_style=self.delimiter_style,
            metadata=metadata or {},
        )
        self._boundary_registry[section_id] = boundary
        
        boundary_json = json.dumps({
            "id": section_id,
            "hash": content_hash,
            "sig": hmac_sig,
            "meta": metadata or {}
        }, separators=(",", ":"))
        
        if self.delimiter_style == DelimiterStyle.XML:
            return f'{open_delim} data-boundary="{boundary_json}">{data}{close_delim}'
        elif self.delimiter_style == DelimiterStyle.MARKDOWN:
            return f"{open_delim}<!-- boundary: {boundary_json} -->{data}{close_delim}"
        else:
            return f"{open_delim}{data}{close_delim}<!-- {boundary_json} -->"
    
    def parse(self, mixed: str) -> ParsedResult:
        """
        Parse mixed content into separated instructions and data.
        
        Args:
            mixed: Mixed content with marked sections
            
        Returns:
            ParsedResult with separated instructions, data, and boundaries
        """
        instructions = []
        data = []
        boundaries = []
        raw_sections = []
        
        import re
        
        if self.delimiter_style == DelimiterStyle.XML:
            # Pattern: <type data-boundary="...">content</type>
            pattern = r'<(instruction|data)\s+data-boundary="([^"]+)">(.*?)</\1>'
            matches = re.findall(pattern, mixed, re.DOTALL)
            
            for section_type, boundary_json, content in matches:
                try:
                    boundary_data = json.loads(boundary_json)
                    section_id = boundary_data["id"]
                    content_hash = boundary_data["hash"]
                    hmac_sig = boundary_data["sig"]
                    metadata = boundary_data.get("meta", {})
                    
                    boundary = SectionBoundary(
                        section_id=section_id,
                        section_type=section_type,
                        content_hash=content_hash,
                        hmac_signature=hmac_sig,
                        delimiter_style=self.delimiter_style,
                        metadata=metadata,
                    )
                    
                    # Verify integrity
                    is_valid = self._verify_boundary(boundary)
                    content_hash_actual = self._compute_content_hash(content)
                    hash_matches = hmac.compare_digest(content_hash, content_hash_actual)
                    
                    raw_sections.append({
                        "type": section_type,
                        "content": content,
                        "boundary": boundary,
                        "valid": is_valid and hash_matches,
                    })
                    
                    if section_type == "instruction":
                        instructions.append(content)
                    else:
                        data.append(content)
                    boundaries.append(boundary)
                    
                except (json.JSONDecodeError, KeyError):
                    # Malformed boundary, treat as raw
                    raw_sections.append({
                        "type": section_type,
                        "content": content,
                        "boundary": None,
                        "valid": False,
                    })
        
        elif self.delimiter_style == DelimiterStyle.MARKDOWN:
            # Pattern: ```type\n<!-- boundary: {...} -->content\n```
            pattern = r'```(instruction|data)\n<!--\s*boundary:\s*(\{.*?\})\s*-->(.*?)\n```'
            matches = re.findall(pattern, mixed, re.DOTALL)
            
            for section_type, boundary_json, content in matches:
                try:
                    boundary_data = json.loads(boundary_json)
                    section_id = boundary_data["id"]
                    content_hash = boundary_data["hash"]
                    hmac_sig = boundary_data["sig"]
                    metadata = boundary_data.get("meta", {})
                    
                    boundary = SectionBoundary(
                        section_id=section_id,
                        section_type=section_type,
                        content_hash=content_hash,
                        hmac_signature=hmac_sig,
                        delimiter_style=self.delimiter_style,
                        metadata=metadata,
                    )
                    
                    is_valid = self._verify_boundary(boundary)
                    content_hash_actual = self._compute_content_hash(content)
                    hash_matches = hmac.compare_digest(content_hash, content_hash_actual)
                    
                    raw_sections.append({
                        "type": section_type,
                        "content": content.strip(),
                        "boundary": boundary,
                        "valid": is_valid and hash_matches,
                    })
                    
                    if section_type == "instruction":
                        instructions.append(content.strip())
                    else:
                        data.append(content.strip())
                    boundaries.append(boundary)
                    
                except (json.JSONDecodeError, KeyError):
                    raw_sections.append({
                        "type": section_type,
                        "content": content.strip(),
                        "boundary": None,
                        "valid": False,
                    })
        
        else:
            # Generic fallback: [type]content[/type]<!-- {...} -->
            pattern = r'\[(instruction|data)\](.*?)\[/\1\]<!--\s*(\{.*?\})\s*-->'
            matches = re.findall(pattern, mixed, re.DOTALL)
            
            for section_type, content, boundary_json in matches:
                try:
                    boundary_data = json.loads(boundary_json)
                    section_id = boundary_data["id"]
                    content_hash = boundary_data["hash"]
                    hmac_sig = boundary_data["sig"]
                    metadata = boundary_data.get("meta", {})
                    
                    boundary = SectionBoundary(
                        section_id=section_id,
                        section_type=section_type,
                        content_hash=content_hash,
                        hmac_signature=hmac_sig,
                        delimiter_style=self.delimiter_style,
                        metadata=metadata,
                    )
                    
                    is_valid = self._verify_boundary(boundary)
                    content_hash_actual = self._compute_content_hash(content)
                    hash_matches = hmac.compare_digest(content_hash, content_hash_actual)
                    
                    raw_sections.append({
                        "type": section_type,
                        "content": content,
                        "boundary": boundary,
                        "valid": is_valid and hash_matches,
                    })
                    
                    if section_type == "instruction":
                        instructions.append(content)
                    else:
                        data.append(content)
                    boundaries.append(boundary)
                    
                except (json.JSONDecodeError, KeyError):
                    raw_sections.append({
                        "type": section_type,
                        "content": content,
                        "boundary": None,
                        "valid": False,
                    })
        
        return ParsedResult(
            instructions=instructions,
            data=data,
            boundaries=boundaries,
            raw_sections=raw_sections,
        )
    
    def verify_all(self, parsed: ParsedResult) -> Tuple[bool, List[str]]:
        """
        Verify all boundaries in a parsed result.
        
        Returns:
            Tuple of (all_valid, list_of_issues)
        """
        issues = []
        all_valid = True
        
        for section in parsed.raw_sections:
            if not section["valid"]:
                all_valid = False
                section_type = section["type"]
                content_preview = section["content"][:50] + "..." if len(section["content"]) > 50 else section["content"]
                issues.append(f"Invalid {section_type} section: {content_preview}")
        
        return all_valid, issues
    
    def get_hmac_key(self) -> bytes:
        """Get the HMAC key (for external verification)."""
        return self.hmac_key
    
    def rotate_hmac_key(self, new_key: Optional[bytes] = None) -> bytes:
        """Rotate the HMAC key."""
        old_key = self.hmac_key
        self.hmac_key = new_key or secrets.token_bytes(self.DEFAULT_HMAC_KEY_LENGTH)
        self._boundary_registry.clear()
        return old_key


# Convenience functions for simple use cases
def quick_wrap_instruction(instruction: str, style: DelimiterStyle = DelimiterStyle.XML) -> str:
    """Quick wrap without persistent separator instance."""
    separator = InstructionDataSeparator(delimiter_style=style)
    return separator.wrap_instruction(instruction)


def quick_wrap_data(data: str, style: DelimiterStyle = DelimiterStyle.XML) -> str:
    """Quick wrap without persistent separator instance."""
    separator = InstructionDataSeparator(delimiter_style=style)
    return separator.wrap_data(data)


def quick_parse(mixed: str, style: DelimiterStyle = DelimiterStyle.XML) -> ParsedResult:
    """Quick parse without persistent separator instance."""
    separator = InstructionDataSeparator(delimiter_style=style)
    return separator.parse(mixed)
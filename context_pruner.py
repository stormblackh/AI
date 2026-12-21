"""
Context Pruner: Auto-summarization and context window management.
LLMLingua-style compression with priority-based retention.
"""

import re
import json
import hashlib
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple, Callable
from pathlib import Path
from enum import Enum
from collections import OrderedDict, defaultdict
import threading


class ContentType(Enum):
    SYSTEM_PROMPT = "system_prompt"
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_RESULT = "tool_result"
    CODE = "code"
    DOCUMENTATION = "documentation"
    ERROR = "error"
    SUMMARY = "summary"


class Priority(Enum):
    CRITICAL = 100    # Always keep (system prompt, current task)
    HIGH = 75         # Recent, important decisions
    MEDIUM = 50       # Relevant context
    LOW = 25          # Older, less relevant
    ARCHIVE = 10      # Keep for reference only


@dataclass
class ContextItem:
    """Single item in context window."""
    item_id: str
    content: str
    content_type: ContentType
    priority: Priority = Priority.MEDIUM
    tokens: int = 0
    timestamp: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    summary: Optional[str] = None
    is_summarized: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["content_type"] = self.content_type.value
        data["priority"] = self.priority.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContextItem":
        data = data.copy()
        data["content_type"] = ContentType(data["content_type"])
        data["priority"] = Priority(data["priority"])
        return cls(**data)
    
    def touch(self):
        """Update access time and count."""
        self.last_accessed = time.time()
        self.access_count += 1


@dataclass
class SummarizationResult:
    """Result of summarization."""
    original_tokens: int
    summary_tokens: int
    compression_ratio: float
    summary: str
    key_points: List[str] = field(default_factory=list)


class TokenEstimator:
    """Estimates token count for text."""
    
    # Rough estimation: ~4 chars per token for English
    CHARS_PER_TOKEN = 4
    
    @classmethod
    def estimate(cls, text: str) -> int:
        """Estimate token count."""
        return max(1, len(text) // cls.CHARS_PER_TOKEN)
    
    @classmethod
    def estimate_items(cls, items: List[ContextItem]) -> int:
        """Estimate total tokens for items."""
        return sum(item.tokens or cls.estimate(item.content) for item in items)


class LLMLinguaCompressor:
    """
    LLMLingua-style context compression.
    Identifies and removes less important tokens while preserving key information.
    """
    
    def __init__(self, 
                 target_ratio: float = 0.5,
                 min_length: int = 50,
                 preserve_keywords: bool = True):
        self.target_ratio = target_ratio
        self.min_length = min_length
        self.preserve_keywords = preserve_keywords
    
    def compress(self, text: str, 
                 keywords: Optional[List[str]] = None,
                 context: Optional[str] = None) -> SummarizationResult:
        """Compress text using LLMLingua-style algorithm."""
        
        original_tokens = TokenEstimator.estimate(text)
        target_tokens = int(original_tokens * self.target_ratio)
        
        if original_tokens <= target_tokens or len(text) < self.min_length:
            return SummarizationResult(
                original_tokens=original_tokens,
                summary_tokens=original_tokens,
                compression_ratio=1.0,
                summary=text
            )
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        # Score sentences
        scored = []
        for i, sent in enumerate(sentences):
            score = self._score_sentence(sent, keywords, context, i, len(sentences))
            scored.append((score, sent))
        
        # Sort by score (descending)
        scored.sort(key=lambda x: x[0], reverse=True)
        
        # Select sentences until target tokens reached
        selected = []
        current_tokens = 0
        
        for score, sent in scored:
            sent_tokens = TokenEstimator.estimate(sent)
            if current_tokens + sent_tokens <= target_tokens:
                selected.append(sent)
                current_tokens += sent_tokens
            elif not selected:
                # Always keep at least one sentence
                selected.append(sent)
                current_tokens += sent_tokens
                break
        
        # Reconstruct in original order
        selected_set = set(selected)
        summary_sentences = [s for s in sentences if s in selected_set]
        summary = " ".join(summary_sentences)
        
        # Extract key points
        key_points = self._extract_key_points(text, keywords)
        
        return SummarizationResult(
            original_tokens=original_tokens,
            summary_tokens=TokenEstimator.estimate(summary),
            compression_ratio=TokenEstimator.estimate(summary) / original_tokens,
            summary=summary,
            key_points=key_points
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _score_sentence(self, sentence: str, 
                       keywords: Optional[List[str]],
                       context: Optional[str],
                       position: int,
                       total: int) -> float:
        """Score sentence importance."""
        score = 0.0
        
        # Position bias (first and last sentences more important)
        if position == 0:
            score += 0.3
        elif position == total - 1:
            score += 0.2
        else:
            score += 0.1 * (1 - position / total)
        
        # Length penalty (very short or very long sentences less important)
        length = len(sentence)
        if 20 <= length <= 200:
            score += 0.1
        elif length > 500:
            score -= 0.1
        
        # Keyword matching
        if keywords:
            keyword_matches = sum(1 for kw in keywords if kw.lower() in sentence.lower())
            score += keyword_matches * 0.15
        
        # Context relevance
        if context:
            context_words = set(context.lower().split())
            sentence_words = set(sentence.lower().split())
            overlap = len(context_words & sentence_words)
            score += overlap * 0.05
        
        # Special patterns (questions, commands, code blocks)
        if sentence.strip().endswith("?"):
            score += 0.1
        if sentence.strip().startswith(("def ", "class ", "function ", "import ", "const ", "let ", "var ")):
            score += 0.2
        if "```" in sentence or "`" in sentence:
            score += 0.15
        
        return score
    
    def _extract_key_points(self, text: str, 
                           keywords: Optional[List[str]]) -> List[str]:
        """Extract key points from text."""
        key_points = []
        
        # Find sentences with keywords
        if keywords:
            sentences = self._split_sentences(text)
            for sent in sentences:
                if any(kw.lower() in sent.lower() for kw in keywords):
                    key_points.append(sent.strip())
        
        # Find definitions, conclusions, important statements
        patterns = [
            r"(?:in conclusion|therefore|thus|hence|as a result|summary:)",
            r"(?:key|important|critical|essential|main|primary)",
            r"(?:definition|defined as|means|refers to)",
            r"(?:error|warning|failed|exception|issue)",
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Extract surrounding sentence
                start = max(0, match.start() - 100)
                end = min(len(text), match.end() + 200)
                context = text[start:end]
                sentences = self._split_sentences(context)
                for sent in sentences:
                    if match.group().lower() in sent.lower():
                        key_points.append(sent.strip())
        
        return list(dict.fromkeys(key_points))[:10]  # Deduplicate, limit


class SlidingWindowManager:
    """Manages sliding window with importance scoring."""
    
    def __init__(self, 
                 max_tokens: int = 8000,
                 window_size: int = 50,
                 decay_factor: float = 0.95):
        self.max_tokens = max_tokens
        self.window_size = window_size
        self.decay_factor = decay_factor
        self.items: OrderedDict[str, ContextItem] = OrderedDict()
        self._lock = threading.Lock()
    
    def add(self, item: ContextItem) -> str:
        """Add item to window."""
        with self._lock:
            # Estimate tokens if not set
            if item.tokens == 0:
                item.tokens = TokenEstimator.estimate(item.content)
            
            self.items[item.item_id] = item
            self._enforce_limit()
            return item.item_id
    
    def get(self, item_id: str) -> Optional[ContextItem]:
        """Get item by ID."""
        with self._lock:
            item = self.items.get(item_id)
            if item:
                item.touch()
                # Move to end (most recent)
                self.items.move_to_end(item_id)
            return item
    
    def remove(self, item_id: str) -> bool:
        """Remove item from window."""
        with self._lock:
            if item_id in self.items:
                del self.items[item_id]
                return True
            return False
    
    def update_priority(self, item_id: str, priority: Priority):
        """Update item priority."""
        with self._lock:
            if item_id in self.items:
                self.items[item_id].priority = priority
                self.items.move_to_end(item_id)
    
    def _enforce_limit(self):
        """Enforce token limit by removing lowest priority items."""
        total_tokens = TokenEstimator.estimate_items(list(self.items.values()))
        
        while total_tokens > self.max_tokens and len(self.items) > 1:
            # Find lowest priority item (excluding CRITICAL)
            lowest = None
            lowest_score = float('inf')
            
            for item in self.items.values():
                if item.priority == Priority.CRITICAL:
                    continue
                
                # Score = priority * recency * frequency
                age = time.time() - item.timestamp
                recency_score = self.decay_factor ** (age / 3600)  # Decay per hour
                freq_score = min(1.0, item.access_count / 10)
                
                score = item.priority.value * recency_score * freq_score
                
                if score < lowest_score:
                    lowest_score = score
                    lowest = item
            
            if lowest:
                total_tokens -= lowest.tokens
                del self.items[lowest.item_id]
            else:
                # Only CRITICAL items left, remove oldest non-critical
                break
    
    def get_context(self, max_tokens: Optional[int] = None) -> List[ContextItem]:
        """Get current context items (most recent first)."""
        with self._lock:
            items = list(reversed(list(self.items.values())))
            
            if max_tokens is None:
                max_tokens = self.max_tokens
            
            result = []
            current_tokens = 0
            
            for item in items:
                if current_tokens + item.tokens <= max_tokens:
                    result.append(item)
                    current_tokens += item.tokens
                elif item.priority == Priority.CRITICAL:
                    # Always include critical items
                    result.append(item)
                    current_tokens += item.tokens
                else:
                    break
            
            return list(reversed(result))  # Return chronological
    
    def get_total_tokens(self) -> int:
        """Get total tokens in window."""
        with self._lock:
            return TokenEstimator.estimate_items(list(self.items.values()))
    
    def clear(self, keep_critical: bool = True):
        """Clear window."""
        with self._lock:
            if keep_critical:
                critical = {k: v for k, v in self.items.items() 
                          if v.priority == Priority.CRITICAL}
                self.items.clear()
                self.items.update(critical)
            else:
                self.items.clear()


class ContextPruner:
    """
    Main context pruning manager.
    Combines sliding window, summarization, and priority-based retention.
    """
    
    def __init__(self, 
                 max_tokens: int = 8000,
                 summarizer: Optional[LLMLinguaCompressor] = None,
                 auto_summarize: bool = True,
                 summarize_threshold: float = 0.8):
        self.max_tokens = max_tokens
        self.summarizer = summarizer or LLMLinguaCompressor(target_ratio=0.3)
        self.auto_summarize = auto_summarize
        self.summarize_threshold = summarize_threshold
        self.window = SlidingWindowManager(max_tokens=max_tokens)
        self.summaries: Dict[str, SummarizationResult] = {}
        self._lock = threading.Lock()
    
    def add_message(self, 
                    content: str,
                    content_type: ContentType,
                    priority: Priority = Priority.MEDIUM,
                    metadata: Optional[Dict[str, Any]] = None,
                    item_id: Optional[str] = None) -> str:
        """Add a message to context."""
        
        if item_id is None:
            item_id = f"{content_type.value}_{hashlib.md5(content.encode()).hexdigest()[:8]}"
        
        item = ContextItem(
            item_id=item_id,
            content=content,
            content_type=content_type,
            priority=priority,
            metadata=metadata or {}
        )
        
        self.window.add(item)
        
        # Check if summarization needed
        if self.auto_summarize:
            self._maybe_summarize()
        
        return item_id
    
    def _maybe_summarize(self):
        """Check and perform summarization if needed."""
        total_tokens = self.window.get_total_tokens()
        
        if total_tokens > self.max_tokens * self.summarize_threshold:
            # Summarize oldest non-critical items
            self._summarize_oldest()
    
    def _summarize_oldest(self):
        """Summarize oldest items to free space."""
        items = self.window.get_context()
        
        # Group by content type for summarization
        by_type = defaultdict(list)
        for item in items:
            if not item.is_summarized and item.priority != Priority.CRITICAL:
                by_type[item.content_type].append(item)
        
        for content_type, type_items in by_type.items():
            if len(type_items) < 2:
                continue
            
            # Sort by age
            type_items.sort(key=lambda x: x.timestamp)
            
            # Summarize oldest half
            to_summarize = type_items[:len(type_items)//2]
            
            if not to_summarize:
                continue
            
            # Combine content
            combined_content = "\n\n".join(item.content for item in to_summarize)
            
            # Extract keywords from recent items
            recent_items = type_items[len(type_items)//2:]
            keywords = self._extract_keywords(recent_items)
            
            # Summarize
            result = self.summarizer.compress(combined_content, keywords=keywords)
            
            # Create summary item
            summary_item = ContextItem(
                item_id=f"summary_{hashlib.md5(combined_content.encode()).hexdigest()[:8]}",
                content=result.summary,
                content_type=ContentType.SUMMARY,
                priority=Priority.HIGH,
                tokens=result.summary_tokens,
                metadata={
                    "summarized_from": [item.item_id for item in to_summarize],
                    "original_tokens": result.original_tokens,
                    "compression_ratio": result.compression_ratio,
                    "key_points": result.key_points
                },
                is_summarized=True
            )
            
            # Remove old items, add summary
            for item in to_summarize:
                self.window.remove(item.item_id)
            
            self.window.add(summary_item)
            self.summaries[summary_item.item_id] = result
            
            # Only do one summarization per call
            break
    
    def _extract_keywords(self, items: List[ContextItem]) -> List[str]:
        """Extract keywords from recent items."""
        keywords = []
        
        for item in items:
            # Extract capitalized words, function names, etc.
            words = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z_][a-z0-9_]*\b', item.content)
            keywords.extend(words)
        
        # Count frequency
        freq = defaultdict(int)
        for kw in keywords:
            freq[kw] += 1
        
        # Return top keywords
        return [kw for kw, _ in sorted(freq.items(), key=lambda x: -x[1])][:20]
    
    def get_context(self, 
                    max_tokens: Optional[int] = None,
                    include_summaries: bool = True) -> List[ContextItem]:
        """Get current context."""
        items = self.window.get_context(max_tokens)
        
        if not include_summaries:
            items = [item for item in items if item.content_type != ContentType.SUMMARY]
        
        return items
    
    def get_context_string(self, 
                          max_tokens: Optional[int] = None,
                          separator: str = "\n\n---\n\n") -> str:
        """Get context as formatted string."""
        items = self.get_context(max_tokens)
        return separator.join(item.content for item in items)
    
    def get_token_usage(self) -> Dict[str, Any]:
        """Get token usage statistics."""
        items = self.get_context()
        
        by_type = defaultdict(int)
        by_priority = defaultdict(int)
        
        for item in items:
            by_type[item.content_type.value] += item.tokens
            by_priority[item.priority.name] += item.tokens
        
        return {
            "total_tokens": sum(item.tokens for item in items),
            "max_tokens": self.max_tokens,
            "utilization": sum(item.tokens for item in items) / self.max_tokens,
            "item_count": len(items),
            "by_type": dict(by_type),
            "by_priority": dict(by_priority),
            "summaries_count": len(self.summaries)
        }
    
    def force_summarize(self, content_type: Optional[ContentType] = None):
        """Force summarization of items."""
        items = self.window.get_context()
        
        if content_type:
            items = [item for item in items if item.content_type == content_type]
        
        if len(items) < 2:
            return
        
        # Group and summarize
        by_type = defaultdict(list)
        for item in items:
            if not item.is_summarized and item.priority != Priority.CRITICAL:
                by_type[item.content_type].append(item)
        
        for ctype, type_items in by_type.items():
            if len(type_items) < 2:
                continue
            
            type_items.sort(key=lambda x: x.timestamp)
            to_summarize = type_items[:len(type_items)//2]
            
            combined = "\n\n".join(item.content for item in to_summarize)
            recent = type_items[len(type_items)//2:]
            keywords = self._extract_keywords(recent)
            
            result = self.summarizer.compress(combined, keywords=keywords)
            
            summary_item = ContextItem(
                item_id=f"summary_{hashlib.md5(combined.encode()).hexdigest()[:8]}",
                content=result.summary,
                content_type=ContentType.SUMMARY,
                priority=Priority.HIGH,
                tokens=result.summary_tokens,
                metadata={
                    "summarized_from": [item.item_id for item in to_summarize],
                    "original_tokens": result.original_tokens,
                    "compression_ratio": result.compression_ratio,
                    "key_points": result.key_points
                },
                is_summarized=True
            )
            
            for item in to_summarize:
                self.window.remove(item.item_id)
            
            self.window.add(summary_item)
            self.summaries[summary_item.item_id] = result
    
    def clear(self, keep_system: bool = True):
        """Clear context."""
        self.window.clear(keep_critical=keep_system)
        self.summaries.clear()
    
    def export_state(self) -> Dict[str, Any]:
        """Export pruner state for persistence."""
        return {
            "max_tokens": self.max_tokens,
            "items": [item.to_dict() for item in self.window.get_context()],
            "summaries": {k: asdict(v) for k, v in self.summaries.items()},
            "token_usage": self.get_token_usage()
        }
    
    def import_state(self, state: Dict[str, Any]):
        """Import pruner state."""
        self.max_tokens = state.get("max_tokens", self.max_tokens)
        self.window.clear()
        
        for item_data in state.get("items", []):
            item = ContextItem.from_dict(item_data)
            self.window.add(item)
        
        for k, v in state.get("summaries", {}).items():
            self.summaries[k] = SummarizationResult(**v)


def create_pruner(max_tokens: int = 8000, 
                 target_ratio: float = 0.5) -> ContextPruner:
    """Create a context pruner with default settings."""
    summarizer = LLMLinguaCompressor(target_ratio=target_ratio)
    return ContextPruner(max_tokens=max_tokens, summarizer=summarizer)


if __name__ == "__main__":
    # Demo
    print("Context Pruner Demo")
    print("="*60)
    
    pruner = create_pruner(max_tokens=1000, target_ratio=0.3)
    
    # Add system prompt (critical)
    pruner.add_message(
        "You are a helpful AI assistant. Follow instructions carefully.",
        ContentType.SYSTEM_PROMPT,
        Priority.CRITICAL
    )
    
    # Add user messages
    for i in range(10):
        pruner.add_message(
            f"User message {i}: Please help me with task {i}. "
            f"This involves multiple steps including research, implementation, and testing.",
            ContentType.USER_MESSAGE,
            Priority.MEDIUM
        )
    
    # Add assistant responses
    for i in range(10):
        pruner.add_message(
            f"Assistant response {i}: I'll help you with task {i}. "
            f"First, let me research the topic. Then I'll implement the solution. "
            f"Finally, I'll write tests to verify everything works correctly. "
            f"The key steps are: 1) Research, 2) Implement, 3) Test.",
            ContentType.ASSISTANT_MESSAGE,
            Priority.MEDIUM
        )
    
    # Add some code
    pruner.add_message(
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        ContentType.CODE,
        Priority.HIGH
    )
    
    # Show usage
    usage = pruner.get_token_usage()
    print(f"\nBefore summarization:")
    print(f"  Total tokens: {usage['total_tokens']}")
    print(f"  Item count: {usage['item_count']}")
    print(f"  Utilization: {usage['utilization']:.1%}")
    
    # Force summarization
    pruner.force_summarize()
    
    usage = pruner.get_token_usage()
    print(f"\nAfter summarization:")
    print(f"  Total tokens: {usage['total_tokens']}")
    print(f"  Item count: {usage['item_count']}")
    print(f"  Utilization: {usage['utilization']:.1%}")
    print(f"  Summaries: {usage['summaries_count']}")
    
    # Show context
    print("\nContext preview:")
    context = pruner.get_context_string(max_tokens=500)
    print(context[:500] + "..." if len(context) > 500 else context)
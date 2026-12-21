"""
Constrained Decoding Module - Phase 6 Task 2
GBNF/Regex/CFG grammar enforcement (Outlines/Guidance integration).
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np


class ConstraintType(Enum):
    """Types of constraints supported."""
    GBNF = "gbnf"           # Grammar-based (Outlines-style)
    REGEX = "regex"         # Regular expression
    CFG = "cfg"             # Context-free grammar
    JSON_SCHEMA = "json_schema"  # JSON Schema validation
    PYDANTIC = "pydantic"   # Pydantic model
    CUSTOM = "custom"       # Custom constraint function


class BackendType(Enum):
    """Backend implementations."""
    OUTLINES = "outlines"
    GUIDANCE = "guidance"
    XGRAMMAR = "xgrammar"
    NATIVE = "native"       # Built-in implementation


@dataclass
class GrammarConstraint:
    """Grammar-based constraint (GBNF/CFG)."""
    grammar: str
    constraint_type: ConstraintType = ConstraintType.GBNF
    start_rule: str = "root"
    fallback: Optional[str] = None


@dataclass
class RegexConstraint:
    """Regex-based constraint."""
    pattern: str
    constraint_type: ConstraintType = ConstraintType.REGEX
    full_match: bool = True


@dataclass
class CFGConstraint:
    """Context-free grammar constraint."""
    rules: dict[str, list[str]]  # Non-terminal -> productions
    start_symbol: str = "S"
    constraint_type: ConstraintType = ConstraintType.CFG


@dataclass
class JSONSchemaConstraint:
    """JSON Schema constraint."""
    schema: dict[str, Any]
    constraint_type: ConstraintType = ConstraintType.JSON_SCHEMA


@dataclass
class PydanticConstraint:
    """Pydantic model constraint."""
    model_class: type
    constraint_type: ConstraintType = ConstraintType.PYDANTIC


Constraint = GrammarConstraint | RegexConstraint | CFGConstraint | JSONSchemaConstraint | PydanticConstraint


@dataclass
class ConstrainedDecodingConfig:
    """Configuration for constrained decoding."""
    backend: BackendType = BackendType.NATIVE
    constraint: Optional[Constraint] = None
    constraints: list[Constraint] = field(default_factory=list)

    # Performance settings
    cache_grammar: bool = True
    max_lookahead: int = 10
    enable_fallback: bool = True

    # Backend-specific
    outlines_model: Optional[str] = None
    guidance_llm: Optional[Any] = None

    # Callbacks
    on_constraint_violation: Optional[Callable[[str, Constraint], None]] = None
    on_generation_complete: Optional[Callable[[str], None]] = None


class ConstraintBackend(ABC):
    """Abstract base for constraint backends."""

    @abstractmethod
    def compile(self, constraint: Constraint) -> Any:
        """Compile constraint to backend-specific format."""
        pass

    @abstractmethod
    def get_allowed_tokens(self, state: Any, prefix: str) -> list[int]:
        """Get allowed token IDs given current state and prefix."""
        pass

    @abstractmethod
    def update_state(self, state: Any, token: int) -> Any:
        """Update state after emitting a token."""
        pass

    @abstractmethod
    def is_complete(self, state: Any) -> bool:
        """Check if generation is complete per constraint."""
        pass

    @abstractmethod
    def reset(self) -> Any:
        """Reset to initial state."""
        pass


class NativeRegexBackend(ConstraintBackend):
    """Native regex constraint backend."""

    def __init__(self):
        self._compiled_patterns: dict[str, re.Pattern] = {}

    def compile(self, constraint: RegexConstraint) -> re.Pattern:
        key = constraint.pattern
        if key not in self._compiled_patterns:
            self._compiled_patterns[key] = re.compile(constraint.pattern)
        return self._compiled_patterns[key]

    def get_allowed_tokens(self, state: re.Pattern, prefix: str) -> list[int]:
        # For regex, we can't easily compute allowed tokens without a tokenizer
        # Return all tokens (256 for byte-level, or vocab size)
        # In practice, this would integrate with a tokenizer
        return list(range(256))

    def update_state(self, state: re.Pattern, token: int) -> re.Pattern:
        return state

    def is_complete(self, state: re.Pattern) -> bool:
        return False

    def reset(self) -> re.Pattern:
        return re.compile("")


class NativeCFGBackend(ConstraintBackend):
    """Native CFG/GBNF constraint backend using Earley parsing."""

    def __init__(self):
        self._parsers: dict[str, Any] = {}

    def compile(self, constraint: CFGConstraint | GrammarConstraint) -> "EarleyParser":
        if isinstance(constraint, GrammarConstraint):
            # Parse GBNF grammar to CFG rules
            rules = self._parse_gbnf(constraint.grammar)
            start_symbol = constraint.start_rule
        else:
            rules = constraint.rules
            start_symbol = constraint.start_symbol

        key = json.dumps(rules, sort_keys=True)
        if key not in self._parsers:
            self._parsers[key] = EarleyParser(rules, start_symbol)
        return self._parsers[key]

    def _parse_gbnf(self, gbnf: str) -> dict[str, list[str]]:
        """Simple GBNF to CFG parser."""
        rules = {}
        lines = gbnf.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '::=' in line:
                lhs, rhs = line.split('::=', 1)
                lhs = lhs.strip()
                # Split alternatives by |
                alternatives = [alt.strip() for alt in rhs.split('|')]
                rules[lhs] = alternatives
        return rules

    def get_allowed_tokens(self, state: "EarleyParser", prefix: str) -> list[int]:
        return state.get_next_terminals(prefix)

    def update_state(self, state: "EarleyParser", token: int) -> "EarleyParser":
        state.advance(token)
        return state

    def is_complete(self, state: "EarleyParser") -> bool:
        return state.is_complete()

    def reset(self) -> "EarleyParser":
        # Return a fresh parser
        return EarleyParser({}, "S")


class EarleyParser:
    """Simple Earley parser for CFG constraints."""

    def __init__(self, rules: dict[str, list[str]], start_symbol: str):
        self.rules = rules
        self.start_symbol = start_symbol
        self.chart: list[set[EarleyItem]] = [set()]
        self._initialize()

    def _initialize(self):
        # Add start rule
        for production in self.rules.get(self.start_symbol, []):
            self.chart[0].add(EarleyItem(self.start_symbol, tuple(production.split()), 0, 0))

    def get_next_terminals(self, prefix: str) -> list[int]:
        """Get allowed next terminals (simplified - returns byte values)."""
        terminals = set()
        for item in self.chart[len(self.chart) - 1]:
            if item.dot < len(item.production):
                symbol = item.production[item.dot]
                if symbol not in self.rules:  # Terminal
                    # Convert to byte representation
                    for b in symbol.encode('utf-8'):
                        terminals.add(b)
        return sorted(terminals) if terminals else list(range(256))

    def advance(self, token: int):
        """Advance parser with a token (byte)."""
        char = chr(token) if token < 256 else str(token)
        new_chart = set()
        for item in self.chart[-1]:
            if item.dot < len(item.production):
                symbol = item.production[item.dot]
                if symbol not in self.rules and symbol == char:
                    new_chart.add(EarleyItem(
                        item.lhs, item.production, item.dot + 1, item.start
                    ))
        self.chart.append(new_chart)
        self._complete()
        self._predict()

    def _predict(self):
        """Predict non-terminals."""
        current = self.chart[-1]
        for item in list(current):
            if item.dot < len(item.production):
                symbol = item.production[item.dot]
                if symbol in self.rules:
                    for prod in self.rules[symbol]:
                        current.add(EarleyItem(symbol, tuple(prod.split()), 0, len(self.chart) - 1))

    def _complete(self):
        """Complete items."""
        current = self.chart[-1]
        for item in list(current):
            if item.dot == len(item.production):
                # Item complete, find items waiting for this
                for prev_item in self.chart[item.start]:
                    if (prev_item.dot < len(prev_item.production) and
                        prev_item.production[prev_item.dot] == item.lhs):
                        current.add(EarleyItem(
                            prev_item.lhs, prev_item.production,
                            prev_item.dot + 1, prev_item.start
                        ))

    def is_complete(self) -> bool:
        """Check if start symbol is complete."""
        for item in self.chart[-1]:
            if (item.lhs == self.start_symbol and
                item.dot == len(item.production) and
                item.start == 0):
                return True
        return False


@dataclass(frozen=True)
class EarleyItem:
    """Earley parser item."""
    lhs: str
    production: tuple[str, ...]
    dot: int
    start: int


class OutlinesBackend(ConstraintBackend):
    """Outlines library backend (lazy import)."""

    def __init__(self, model_name: Optional[str] = None):
        self._model_name = model_name
        self._outlines = None
        self._model = None
        self._compiled_grammars: dict[str, Any] = {}

    def _ensure_outlines(self):
        if self._outlines is None:
            try:
                import outlines
                self._outlines = outlines
            except ImportError:
                raise RuntimeError("Outlines not installed. Install with: pip install outlines")

    def _ensure_model(self):
        if self._model is None and self._model_name:
            self._ensure_outlines()
            self._model = self._outlines.models.transformers(self._model_name)

    def compile(self, constraint: GrammarConstraint) -> Any:
        self._ensure_outlines()
        key = constraint.grammar
        if key not in self._compiled_grammars:
            if self._model is None:
                self._model = self._outlines.models.transformers("gpt2")  # Default
            self._compiled_grammars[key] = self._outlines.generate.cfg(
                self._model, constraint.grammar
            )
        return self._compiled_grammars[key]

    def get_allowed_tokens(self, state: Any, prefix: str) -> list[int]:
        # Outlines handles this internally
        return list(range(50000))  # Placeholder

    def update_state(self, state: Any, token: int) -> Any:
        return state

    def is_complete(self, state: Any) -> bool:
        return False

    def reset(self) -> Any:
        return None


class GuidanceBackend(ConstraintBackend):
    """Guidance library backend (lazy import)."""

    def __init__(self, llm: Optional[Any] = None):
        self._llm = llm
        self._guidance = None
        self._programs: dict[str, Any] = {}

    def _ensure_guidance(self):
        if self._guidance is None:
            try:
                import guidance
                self._guidance = guidance
            except ImportError:
                raise RuntimeError("Guidance not installed. Install with: pip install guidance")

    def compile(self, constraint: GrammarConstraint) -> Any:
        self._ensure_guidance()
        key = constraint.grammar
        if key not in self._programs:
            if self._llm is None:
                self._llm = self._guidance.llms.Transformers("gpt2")
            program = self._guidance(f"{constraint.grammar}")
            self._programs[key] = program
        return self._programs[key]

    def get_allowed_tokens(self, state: Any, prefix: str) -> list[int]:
        return list(range(50000))

    def update_state(self, state: Any, token: int) -> Any:
        return state

    def is_complete(self, state: Any) -> bool:
        return False

    def reset(self) -> Any:
        return None


class ConstrainedDecoder:
    """Main constrained decoding orchestrator."""

    def __init__(self, config: ConstrainedDecodingConfig):
        self.config = config
        self.backends: dict[ConstraintType, ConstraintBackend] = {}
        self.state = {}
        self._compiled_constraints: list[tuple[Constraint, Any, ConstraintBackend]] = []

        if config.constraint:
            self.add_constraint(config.constraint)
        for c in config.constraints:
            self.add_constraint(c)

    def _get_backend(self, constraint_type: ConstraintType) -> ConstraintBackend:
        if constraint_type not in self.backends:
            if self.config.backend == BackendType.OUTLINES:
                self.backends[constraint_type] = OutlinesBackend(self.config.outlines_model)
            elif self.config.backend == BackendType.GUIDANCE:
                self.backends[constraint_type] = GuidanceBackend(self.config.guidance_llm)
            elif self.config.backend == BackendType.NATIVE:
                if constraint_type == ConstraintType.REGEX:
                    self.backends[constraint_type] = NativeRegexBackend()
                elif constraint_type == ConstraintType.CFG:
                    self.backends[constraint_type] = NativeCFGBackend()
                elif constraint_type == ConstraintType.GBNF:
                    # GBNF uses CFG backend with parsed grammar
                    self.backends[constraint_type] = NativeCFGBackend()
                else:
                    self.backends[constraint_type] = NativeRegexBackend()
            else:
                self.backends[constraint_type] = NativeRegexBackend()
        return self.backends[constraint_type]

    def add_constraint(self, constraint: Constraint):
        """Add a constraint to the decoder."""
        backend = self._get_backend(constraint.constraint_type)
        compiled = backend.compile(constraint)
        self._compiled_constraints.append((constraint, compiled, backend))

    def get_allowed_token_ids(self, prefix: str = "") -> list[int]:
        """Get allowed token IDs for the next position."""
        if not self._compiled_constraints:
            return list(range(256))

        # Intersect allowed tokens from all constraints
        allowed_sets = []
        for constraint, compiled, backend in self._compiled_constraints:
            allowed = backend.get_allowed_tokens(compiled, prefix)
            allowed_sets.append(set(allowed))

        if not allowed_sets:
            return list(range(256))

        intersection = set.intersection(*allowed_sets)
        return sorted(intersection) if intersection else list(range(256))

    def step(self, token_id: int, prefix: str = "") -> bool:
        """Advance decoder state with a token."""
        for constraint, compiled, backend in self._compiled_constraints:
            backend.update_state(compiled, token_id)

        # Check for violations
        allowed = self.get_allowed_token_ids(prefix)
        if token_id not in allowed and self.config.enable_fallback:
            if self.config.on_constraint_violation:
                for constraint, _, _ in self._compiled_constraints:
                    self.config.on_constraint_violation(
                        f"Token {token_id} not allowed by {constraint.constraint_type.value}",
                        constraint
                    )
            return False
        return True

    def is_complete(self) -> bool:
        """Check if all constraints are satisfied."""
        return all(
            backend.is_complete(compiled)
            for _, compiled, backend in self._compiled_constraints
        )

    def reset(self):
        """Reset decoder state."""
        self.state = {}
        for _, compiled, backend in self._compiled_constraints:
            backend.reset()

    def generate(
        self,
        logits_fn: Callable[[list[int]], np.ndarray],
        max_tokens: int = 100,
        prefix: str = "",
    ) -> str:
        """Generate text respecting constraints."""
        tokens = []
        current_prefix = prefix

        for _ in range(max_tokens):
            logits = logits_fn(tokens)
            allowed_ids = self.get_allowed_token_ids(current_prefix)

            # Mask disallowed tokens
            masked_logits = np.full_like(logits, -np.inf)
            masked_logits[allowed_ids] = logits[allowed_ids]

            # Sample (greedy for now)
            token_id = int(np.argmax(masked_logits))
            tokens.append(token_id)

            # Update state
            self.step(token_id, current_prefix)

            # Decode prefix (simplified - would use actual tokenizer)
            try:
                current_prefix = bytes(tokens).decode('utf-8', errors='ignore')
            except:
                current_prefix = str(tokens)

            if self.is_complete():
                break

        result = current_prefix
        if self.config.on_generation_complete:
            self.config.on_generation_complete(result)
        return result


def create_constrained_decoder(
    constraint: Optional[Constraint] = None,
    backend: BackendType = BackendType.NATIVE,
    **kwargs,
) -> ConstrainedDecoder:
    """Factory function to create a ConstrainedDecoder."""
    config = ConstrainedDecodingConfig(
        backend=backend,
        constraint=constraint,
        **kwargs,
    )
    return ConstrainedDecoder(config)


# Helper functions for common constraints
def json_schema_constraint(schema: dict[str, Any]) -> JSONSchemaConstraint:
    """Create a JSON Schema constraint."""
    return JSONSchemaConstraint(schema=schema)


def pydantic_constraint(model_class: type) -> PydanticConstraint:
    """Create a Pydantic model constraint."""
    return PydanticConstraint(model_class=model_class)


def regex_constraint(pattern: str, full_match: bool = True) -> RegexConstraint:
    """Create a regex constraint."""
    return RegexConstraint(pattern=pattern, full_match=full_match)


def gbnf_constraint(grammar: str, start_rule: str = "root") -> GrammarConstraint:
    """Create a GBNF grammar constraint."""
    return GrammarConstraint(grammar=grammar, start_rule=start_rule)


def cfg_constraint(rules: dict[str, list[str]], start_symbol: str = "S") -> CFGConstraint:
    """Create a CFG constraint."""
    return CFGConstraint(rules=rules, start_symbol=start_symbol)


# Example grammars
EXAMPLE_GRAMMARS = {
    "json": r"""
    root ::= object
    object ::= "{" members? "}"
    members ::= pair ("," pair)*
    pair ::= string ":" value
    value ::= string | number | object | array | "true" | "false" | "null"
    array ::= "[" elements? "]"
    elements ::= value ("," value)*
    string ::= '"' [^"\\]* ('\\' . [^"\\]*)* '"'
    number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
    """,

    "sql_select": r"""
    root ::= select_stmt
    select_stmt ::= "SELECT" columns "FROM" table_name where_clause?
    columns ::= "*" | column_list
    column_list ::= identifier ("," identifier)*
    table_name ::= identifier
    where_clause ::= "WHERE" condition
    condition ::= identifier operator value
    operator ::= "=" | "!=" | ">" | "<" | ">=" | "<="
    value ::= string | number
    identifier ::= [a-zA-Z_][a-zA-Z0-9_]*
    string ::= "'" [^']* "'"
    number ::= [0-9]+
    """,

    "csv_row": r"""
    root ::= row
    row ::= field ("," field)* "\n"
    field ::= [^,\n]*
    """,
}
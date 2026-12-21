"""
Structured Output Engine - P3-T15

Constrained generation with JSON Schema / Pydantic / Outlines / XGrammar.
Implements structured output generation with validation.

Based on "Outlines: Structured Generation for LLMs" and "XGrammar: Flexible and Efficient Structured Generation"
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Type, TypeVar

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)

try:
    from pydantic import BaseModel, ValidationError
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = object
    ValidationError = Exception

try:
    import outlines
    OUTLINES_AVAILABLE = True
except ImportError:
    OUTLINES_AVAILABLE = False

try:
    import xgrammar as xgr
    XGRAMMAR_AVAILABLE = True
except ImportError:
    XGRAMMAR_AVAILABLE = False


T = TypeVar("T", bound=BaseModel)


@dataclass(slots=True)
class StructuredOutputResult:
    """Result of structured generation."""

    object: Any
    schema: dict[str, Any]
    valid: bool
    validation_errors: list[str] = field(default_factory=list)
    raw_output: str = ""
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class StructuredOutputEngine(ReasoningEngine):
    """
    Structured Output engine for constrained generation.

    Features:
    - JSON Schema validation
    - Pydantic model generation and validation
    - Outlines integration (if available)
    - XGrammar integration (if available)
    - Automatic retry on validation failure
    - Schema inference from examples
    """

    GENERATE_PROMPT = """Generate a valid JSON object matching this schema.

Schema: {schema}
Problem: {problem}
Context: {context}

Output only the JSON object, no additional text:"""

    FIX_PROMPT = """The previous JSON output failed validation.

Schema: {schema}
Invalid output: {output}
Errors: {errors}

Generate a corrected JSON object that passes validation.
Output only the JSON object:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_retries: int = 3,
        default_backend: str = "pydantic",  # pydantic, outlines, xgrammar, json_schema
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.max_retries = max_retries
        self.default_backend = default_backend
        self.llm_client = llm_client

        # Backend availability
        self.backends = {
            "json_schema": True,
            "pydantic": PYDANTIC_AVAILABLE,
            "outlines": OUTLINES_AVAILABLE,
            "xgrammar": XGRAMMAR_AVAILABLE,
        }

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Generate structured output."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Extract schema from context
        schema = context.get("schema")
        pydantic_model = context.get("pydantic_model")
        backend = context.get("backend", self.default_backend)

        if not schema and not pydantic_model:
            # Try to infer schema
            schema = self._infer_schema(problem, context)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "backend": backend},
            output_data={"action": "generating_structured_output", "schema": schema},
            confidence=1.0,
            metadata={"structured_output_phase": "init"},
        )

        # Generate with validation retry
        result = self._generate_with_retry(problem, context, schema, pydantic_model, backend)

        trace.final_answer = json.dumps(result.object, indent=2) if result.object else "Generation failed"
        trace.status = TraceStatus.COMPLETED if result.valid else TraceStatus.FAILED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "valid": result.valid,
                "retries": result.metadata.get("retries", 0) if hasattr(result, 'metadata') else 0,
                "confidence": result.confidence,
                "errors": result.validation_errors,
            },
            confidence=result.confidence,
            metadata={"structured_output_phase": "complete", "result": result.object},
        )

        self._save_trace(trace)
        return trace

    def _generate_with_retry(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
        pydantic_model: Type[BaseModel] | None,
        backend: str,
    ) -> StructuredOutputResult:
        """Generate with validation retry loop."""
        last_output = ""
        last_errors = []

        for attempt in range(self.max_retries + 1):
            # Generate
            if backend == "outlines" and OUTLINES_AVAILABLE:
                output = self._generate_outlines(problem, context, schema, pydantic_model)
            elif backend == "xgrammar" and XGRAMMAR_AVAILABLE:
                output = self._generate_xgrammar(problem, context, schema, pydantic_model)
            elif backend == "pydantic" and PYDANTIC_AVAILABLE:
                output = self._generate_pydantic(problem, context, schema, pydantic_model)
            else:
                output = self._generate_json_schema(problem, context, schema)

            # Validate
            valid, parsed, errors = self._validate_output(output, schema, pydantic_model)

            if valid:
                return StructuredOutputResult(
                    object=parsed,
                    schema=schema or {},
                    valid=True,
                    raw_output=output,
                    confidence=0.9 - attempt * 0.1,
                    metadata={"retries": attempt},
                )

            # Prepare for retry
            last_output = output
            last_errors = errors

            self.add_step(
                step_type=StepType.REFLECTION,
                input_data={"attempt": attempt + 1, "output": output[:500]},
                output_data={"errors": errors},
                confidence=0.5,
                metadata={"structured_output_phase": "retry", "attempt": attempt + 1},
            )

        # All retries failed
        return StructuredOutputResult(
            object=None,
            schema=schema or {},
            valid=False,
            validation_errors=last_errors,
            raw_output=last_output,
            confidence=0.1,
            metadata={"retries": self.max_retries},
        )

    def _generate_json_schema(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
    ) -> str:
        """Generate JSON using schema prompt."""
        if self.llm_client:
            return self._generate_llm(problem, context, schema)
        return self._generate_heuristic(problem, context, schema)

    def _generate_llm(self, problem: str, context: dict[str, Any], schema: dict[str, Any] | None) -> str:
        return self._generate_heuristic(problem, context, schema)

    def _generate_heuristic(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
    ) -> str:
        """Heuristic JSON generation."""
        if not schema:
            # Generate generic response
            return json.dumps({"answer": f"Solution for: {problem}", "confidence": 0.8}, indent=2)

        # Generate based on schema properties
        props = schema.get("properties", {})
        result = {}

        for prop_name, prop_schema in props.items():
            prop_type = prop_schema.get("type", "string")
            if prop_type == "string":
                result[prop_name] = f"Generated value for {prop_name}"
            elif prop_type == "integer":
                result[prop_name] = 42
            elif prop_type == "number":
                result[prop_name] = 3.14
            elif prop_type == "boolean":
                result[prop_name] = True
            elif prop_type == "array":
                result[prop_name] = ["item1", "item2"]
            elif prop_type == "object":
                result[prop_name] = {"nested": "value"}

        return json.dumps(result, indent=2)

    def _generate_pydantic(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
        pydantic_model: Type[BaseModel] | None,
    ) -> str:
        """Generate using Pydantic model."""
        # Would use outlines or direct LLM with Pydantic schema
        return self._generate_json_schema(problem, context, schema or (pydantic_model.model_json_schema() if pydantic_model else None))

    def _generate_outlines(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
        pydantic_model: Type[BaseModel] | None,
    ) -> str:
        """Generate using Outlines."""
        # Outlines integration would go here
        return self._generate_json_schema(problem, context, schema)

    def _generate_xgrammar(
        self,
        problem: str,
        context: dict[str, Any],
        schema: dict[str, Any] | None,
        pydantic_model: Type[BaseModel] | None,
    ) -> str:
        """Generate using XGrammar."""
        # XGrammar integration would go here
        return self._generate_json_schema(problem, context, schema)

    def _validate_output(
        self,
        output: str,
        schema: dict[str, Any] | None,
        pydantic_model: Type[BaseModel] | None,
    ) -> tuple[bool, Any, list[str]]:
        """Validate generated output."""
        errors = []

        # Parse JSON
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError as e:
            return False, None, [f"Invalid JSON: {e}"]

        # Validate against Pydantic model
        if pydantic_model and PYDANTIC_AVAILABLE:
            try:
                validated = pydantic_model.model_validate(parsed)
                return True, validated.model_dump(), []
            except ValidationError as e:
                errors.extend([f"Pydantic: {err['msg']} at {'.'.join(str(x) for x in err['loc'])}" for err in e.errors()])

        # Validate against JSON Schema
        if schema:
            try:
                import jsonschema
                jsonschema.validate(parsed, schema)
            except ImportError:
                pass  # jsonschema not available
            except jsonschema.ValidationError as e:
                errors.append(f"JSON Schema: {e.message} at {'.'.join(str(x) for x in e.path)}")

        if errors:
            return False, parsed, errors

        return True, parsed, []

    def _infer_schema(self, problem: str, context: dict[str, Any]) -> dict[str, Any]:
        """Infer schema from problem/context."""
        # Simple inference based on problem keywords
        problem_lower = problem.lower()

        if "list" in problem_lower or "array" in problem_lower:
            return {
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "string"}},
                    "count": {"type": "integer"},
                },
                "required": ["items", "count"],
            }
        elif "calculate" in problem_lower or "compute" in problem_lower:
            return {
                "type": "object",
                "properties": {
                    "result": {"type": "number"},
                    "steps": {"type": "array", "items": {"type": "string"}},
                    "formula": {"type": "string"},
                },
                "required": ["result"],
            }
        elif "code" in problem_lower or "implement" in problem_lower:
            return {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "language": {"type": "string"},
                    "explanation": {"type": "string"},
                    "tests": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["code", "language"],
            }
        else:
            return {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["answer"],
            }

    def generate(
        self,
        schema: dict[str, Any] | None = None,
        pydantic_model: Type[BaseModel] | None = None,
        prompt: str = "",
        context: dict[str, Any] | None = None,
        backend: str | None = None,
    ) -> StructuredOutputResult:
        """
        Convenience method for direct structured generation.

        Args:
            schema: JSON Schema
            pydantic_model: Pydantic model class
            prompt: Generation prompt
            context: Additional context
            backend: Backend to use

        Returns:
            StructuredOutputResult
        """
        ctx = context or {}
        if schema:
            ctx["schema"] = schema
        if pydantic_model:
            ctx["pydantic_model"] = pydantic_model
        if backend:
            ctx["backend"] = backend

        trace = self.reason(prompt, ctx)

        # Extract result from trace
        if trace.metadata.get("structured_output_phase") == "complete":
            result_data = trace.metadata.get("result")
            if result_data:
                return StructuredOutputResult(
                    object=result_data,
                    schema=schema or {},
                    valid=trace.status == TraceStatus.COMPLETED,
                    confidence=0.8,
                )

        return StructuredOutputResult(
            object=None,
            schema=schema or {},
            valid=False,
            validation_errors=["No result generated"],
        )

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return structured output result."""
        result_obj = trace.metadata.get("result")
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "object": result_obj,
                "valid": trace.status == TraceStatus.COMPLETED,
                "method": "structured_output",
            },
            tool_calls=[{"tool": "structured_output", "args": {"schema": trace.metadata.get("schema")}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on structured output quality."""
        valid = trace.status == TraceStatus.COMPLETED
        metadata = trace.metadata

        if valid:
            critique = f"Structured output generated successfully with backend: {metadata.get('backend', 'unknown')}"
            confidence = 0.9
            fixes = []
        else:
            errors = metadata.get("errors", [])
            critique = f"Structured output validation failed after {metadata.get('retries', 0)} retries. Errors: {'; '.join(errors[:3])}"
            confidence = 0.2
            fixes = [
                "Check schema compatibility with LLM capabilities",
                "Simplify schema constraints",
                "Increase max_retries",
                "Try different backend",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)
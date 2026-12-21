"""
Unit tests for reasoning_engine and reasoning_trace modules.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from reasoning_trace import (
    ActionResult,
    ReasoningStep,
    ReasoningTrace,
    Reflection,
    StepType,
    TraceStatus,
    TraceQuery,
    append_step_to_jsonl,
    create_trace,
    save_trace,
)
from reasoning_engine import (
    ContextManager,
    DummyReasoningEngine,
    EngineRegistry,
    ReasoningEngine,
    create_engine,
)


class TestReasoningStep:
    """Tests for ReasoningStep dataclass."""

    def test_create_step(self):
        step = ReasoningStep(
            type=StepType.THOUGHT,
            input={"question": "test"},
            output={"answer": "test"},
            confidence=0.9,
            duration_ms=100,
        )
        assert step.type == StepType.THOUGHT
        assert step.confidence == 0.9
        assert step.duration_ms == 100

    def test_step_validation_confidence(self):
        with pytest.raises(ValueError):
            ReasoningStep(confidence=1.5)
        with pytest.raises(ValueError):
            ReasoningStep(confidence=-0.1)

    def test_step_validation_duration(self):
        with pytest.raises(ValueError):
            ReasoningStep(duration_ms=-1)

    def test_step_serialization(self):
        step = ReasoningStep(
            type=StepType.ACTION,
            input={"tool": "search"},
            output={"results": []},
        )
        data = step.to_dict()
        assert data["type"] == "action"
        restored = ReasoningStep.from_dict(data)
        assert restored.type == StepType.ACTION

    def test_step_auto_id(self):
        step1 = ReasoningStep()
        step2 = ReasoningStep()
        assert step1.step_id != step2.step_id


class TestActionResult:
    """Tests for ActionResult dataclass."""

    def test_create_result(self):
        result = ActionResult(success=True, output={"data": "test"})
        assert result.success is True
        assert result.error is None

    def test_failed_result(self):
        result = ActionResult(success=False, error="Something failed")
        assert result.success is False
        assert result.error == "Something failed"

    def test_serialization(self):
        result = ActionResult(success=True, tool_calls=[{"tool": "test"}])
        data = result.to_dict()
        restored = ActionResult.from_dict(data)
        assert restored.success is True
        assert len(restored.tool_calls) == 1


class TestReflection:
    """Tests for Reflection dataclass."""

    def test_create_reflection(self):
        refl = Reflection(critique="Good", fixes=["fix1"], confidence=0.8)
        assert refl.critique == "Good"
        assert refl.fixes == ["fix1"]
        assert refl.confidence == 0.8

    def test_validation(self):
        with pytest.raises(ValueError):
            Reflection(critique="test", confidence=1.5)


class TestReasoningTrace:
    """Tests for ReasoningTrace model."""

    def test_create_trace(self):
        trace = create_trace("Test problem", {"key": "value"})
        assert trace.problem == "Test problem"
        assert trace.metadata["key"] == "value"
        assert trace.status == TraceStatus.IN_PROGRESS
        assert trace.trace_id is not None

    def test_add_step(self):
        trace = create_trace("Test")
        step = ReasoningStep(type=StepType.THOUGHT, input={}, output={})
        trace.add_step(step)
        assert len(trace.steps) == 1

    def test_filter_steps_by_type(self):
        trace = create_trace("Test")
        trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
        trace.add_step(ReasoningStep(type=StepType.ACTION, input={}, output={}))
        trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))

        thoughts = trace.get_steps_by_type(StepType.THOUGHT)
        assert len(thoughts) == 2

        actions = trace.get_steps_by_type(StepType.ACTION)
        assert len(actions) == 1

    def test_filter_steps_by_confidence(self):
        trace = create_trace("Test")
        trace.add_step(ReasoningStep(confidence=0.9, input={}, output={}))
        trace.add_step(ReasoningStep(confidence=0.5, input={}, output={}))
        trace.add_step(ReasoningStep(confidence=0.7, input={}, output={}))

        high_conf = trace.get_steps_above_confidence(0.8)
        assert len(high_conf) == 1

    def test_json_serialization(self):
        trace = create_trace("Test problem")
        trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
        trace.final_answer = "Answer"
        trace.status = TraceStatus.COMPLETED

        json_str = trace.to_json()
        restored = ReasoningTrace.from_json(json_str)

        assert restored.problem == "Test problem"
        assert restored.final_answer == "Answer"
        assert restored.status == TraceStatus.COMPLETED
        assert len(restored.steps) == 1

    def test_jsonl_serialization(self):
        trace = create_trace("Test problem")
        trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
        trace.final_answer = "Answer"

        jsonl = trace.to_jsonl()
        lines = jsonl.strip().split("\n")
        assert len(lines) == 2  # header + 1 step

        header = json.loads(lines[0])
        assert header["_type"] == "trace_header"
        assert header["problem"] == "Test problem"

        step = json.loads(lines[1])
        assert step["_type"] == "step"
        assert step["type"] == "thought"

    def test_jsonl_deserialization(self):
        trace = create_trace("Test problem")
        trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
        trace.final_answer = "Answer"

        jsonl = trace.to_jsonl()
        restored = ReasoningTrace.from_jsonl(jsonl)

        assert restored.problem == "Test problem"
        assert restored.final_answer == "Answer"
        assert len(restored.steps) == 1


class TestTraceQuery:
    """Tests for TraceQuery."""

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)
            trace = create_trace("Test problem")
            trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
            trace.final_answer = "Answer"
            trace.status = TraceStatus.COMPLETED

            save_trace(trace, tmpdir)

            loaded = query.get_trace(trace.trace_id)
            assert loaded is not None
            assert loaded.problem == "Test problem"
            assert loaded.final_answer == "Answer"

    def test_list_traces(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)

            for i in range(3):
                trace = create_trace(f"Problem {i}")
                trace.status = TraceStatus.COMPLETED
                save_trace(trace, tmpdir)

            traces = query.list_traces(limit=10)
            assert len(traces) == 3

    def test_filter_by_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)

            trace1 = create_trace("P1")
            trace1.status = TraceStatus.COMPLETED
            save_trace(trace1, tmpdir)

            trace2 = create_trace("P2")
            trace2.status = TraceStatus.FAILED
            save_trace(trace2, tmpdir)

            completed = query.filter(status=TraceStatus.COMPLETED)
            assert len(completed) == 1
            assert completed[0].problem == "P1"

    def test_filter_by_step_type(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)

            trace1 = create_trace("P1")
            trace1.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}))
            save_trace(trace1, tmpdir)

            trace2 = create_trace("P2")
            trace2.add_step(ReasoningStep(type=StepType.ACTION, input={}, output={}))
            save_trace(trace2, tmpdir)

            with_actions = query.filter(step_type=StepType.ACTION)
            assert len(with_actions) == 1
            assert with_actions[0].problem == "P2"

    def test_filter_by_confidence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)

            trace1 = create_trace("P1")
            trace1.add_step(ReasoningStep(confidence=0.9, input={}, output={}))
            save_trace(trace1, tmpdir)

            trace2 = create_trace("P2")
            trace2.add_step(ReasoningStep(confidence=0.5, input={}, output={}))
            save_trace(trace2, tmpdir)

            high_conf = query.filter(min_confidence=0.8)
            assert len(high_conf) == 1
            assert high_conf[0].problem == "P1"

    def test_get_steps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            query = TraceQuery(tmpdir)

            trace = create_trace("Test")
            trace.add_step(ReasoningStep(type=StepType.THOUGHT, input={}, output={}, confidence=0.9))
            trace.add_step(ReasoningStep(type=StepType.ACTION, input={}, output={}, confidence=0.5))
            save_trace(trace, tmpdir)

            all_steps = query.get_steps(trace.trace_id)
            assert len(all_steps) == 2

            thoughts = query.get_steps(trace.trace_id, step_type=StepType.THOUGHT)
            assert len(thoughts) == 1

            high_conf = query.get_steps(trace.trace_id, min_confidence=0.8)
            assert len(high_conf) == 1


class TestContextManager:
    """Tests for ContextManager."""

    def test_basic_operations(self):
        ctx = ContextManager(max_entries=10)
        ctx.set("key1", "value1")
        assert ctx.get("key1") == "value1"
        assert ctx.get("missing", "default") == "default"

    def test_priority_eviction(self):
        ctx = ContextManager(max_entries=2)
        ctx.set("low", "value1", priority=0)
        ctx.set("medium", "value2", priority=5)
        ctx.set("high", "value3", priority=10)  # Should evict low

        assert ctx.has("high")
        assert ctx.has("medium")
        assert not ctx.has("low")

    def test_access_updates(self):
        ctx = ContextManager(max_entries=2)
        ctx.set("a", "1", priority=0)
        ctx.set("b", "2", priority=0)
        ctx.get("a")  # Access a
        ctx.set("c", "3", priority=0)  # Should evict b (least recently accessed)

        assert ctx.has("a")
        assert ctx.has("c")
        assert not ctx.has("b")

    def test_get_all(self):
        ctx = ContextManager()
        ctx.set("a", 1)
        ctx.set("b", 2)
        all_ctx = ctx.get_all()
        assert all_ctx == {"a": 1, "b": 2}

    def test_clear(self):
        ctx = ContextManager()
        ctx.set("a", 1)
        ctx.clear()
        assert len(ctx) == 0


class TestEngineRegistry:
    """Tests for EngineRegistry."""

    def test_register_and_get(self):
        class TestEngine(ReasoningEngine):
            def reason(self, problem, context):
                return create_trace(problem)
            def act(self, trace):
                return ActionResult(success=True)
            def reflect(self, trace, result):
                return Reflection(critique="test")

        EngineRegistry.register("test", TestEngine)
        engine_class = EngineRegistry.get("test")
        assert engine_class == TestEngine

    def test_create_engine(self):
        engine = EngineRegistry.create("dummy")
        assert isinstance(engine, DummyReasoningEngine)

    def test_list_engines(self):
        engines = EngineRegistry.list_engines()
        assert "dummy" in engines

    def test_unregister(self):
        class TempEngine(ReasoningEngine):
            def reason(self, problem, context):
                return create_trace(problem)
            def act(self, trace):
                return ActionResult(success=True)
            def reflect(self, trace, result):
                return Reflection(critique="test")

        EngineRegistry.register("temp", TempEngine)
        assert EngineRegistry.unregister("temp")
        assert "temp" not in EngineRegistry.list_engines()


class TestDummyReasoningEngine:
    """Tests for DummyReasoningEngine."""

    def test_solve(self):
        engine = DummyReasoningEngine()
        trace, result, reflection = engine.solve("Test problem")

        assert trace.problem == "Test problem"
        assert trace.status == TraceStatus.COMPLETED
        assert result.success is True
        assert reflection.critique == "Dummy reflection"

    def test_reason(self):
        engine = DummyReasoningEngine()
        trace = engine.reason("Test", {})

        assert len(trace.steps) == 2
        assert trace.steps[0].type == StepType.THOUGHT
        assert trace.steps[1].type == StepType.ACTION

    def test_act(self):
        engine = DummyReasoningEngine()
        trace = create_trace("Test")
        trace.final_answer = "Answer"
        result = engine.act(trace)

        assert result.success is True
        assert result.output["answer"] == "Answer"

    def test_reflect(self):
        engine = DummyReasoningEngine()
        trace = create_trace("Test")
        result = ActionResult(success=True)
        reflection = engine.reflect(trace, result)

        assert reflection.critique == "Dummy reflection"
        assert reflection.confidence == 0.9


class TestCreateEngine:
    """Tests for create_engine convenience function."""

    def test_create_default(self):
        engine = create_engine()
        assert isinstance(engine, DummyReasoningEngine)

    def test_create_named(self):
        engine = create_engine("dummy")
        assert isinstance(engine, DummyReasoningEngine)

    def test_create_with_trace_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = create_engine(trace_dir=tmpdir)
            assert engine.trace_dir == Path(tmpdir)


class TestAppendStepToJsonl:
    """Tests for append_step_to_jsonl."""

    def test_append_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_id = "test-trace"
            step = ReasoningStep(
                type=StepType.THOUGHT,
                input={"q": "test"},
                output={"a": "test"},
            )

            path = append_step_to_jsonl(trace_id, step, tmpdir)
            assert path.exists()

            lines = path.read_text().strip().split("\n")
            assert len(lines) == 1
            data = json.loads(lines[0])
            assert data["_type"] == "step"
            assert data["trace_id"] == trace_id
            assert data["type"] == "thought"


class TestIntegration:
    """Integration tests."""

    def test_full_cycle_with_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = create_engine(trace_dir=tmpdir)
            trace, result, reflection = engine.solve("Integration test")

            # Verify trace was saved
            query = TraceQuery(tmpdir)
            loaded = query.get_trace(trace.trace_id)
            assert loaded is not None
            assert loaded.problem == "Integration test"
            assert loaded.status == TraceStatus.COMPLETED

    def test_context_persistence_across_calls(self):
        engine = create_engine()
        engine.set_context("user", "Alice", priority=10)

        trace, _, _ = engine.solve("Test")
        assert engine.get_context("user") == "Alice"

    def test_step_timer_context_manager(self):
        engine = create_engine()
        trace = create_trace("Test")
        engine._current_trace = trace

        with engine.step_timer(StepType.ACTION, {"tool": "test"}) as step:
            step.output = {"result": "ok"}
            step.confidence = 0.95

        assert len(trace.steps) == 1
        assert trace.steps[0].type == StepType.ACTION
        assert trace.steps[0].output == {"result": "ok"}
        assert trace.steps[0].confidence == 0.95


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
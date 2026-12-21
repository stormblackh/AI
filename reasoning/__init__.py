"""
Phase 3 Reasoning Frameworks Package

Exports all reasoning engine implementations extending ReasoningEngine base class.
"""

from reasoning_engine import (
    ReasoningEngine,
    EngineRegistry,
    ContextManager,
    ContextEntry,
    create_engine,
    DummyReasoningEngine,
)

# Phase 3 Reasoning Engines
from .cot_engine import CoTEngine
from .zero_shot_cot import ZeroShotCoTEngine
from .auto_cot import AutoCoTEngine
from .tot_engine import ToTEngine
from .got_engine import GoTEngine
from .sot_engine import SoTEngine
from .react_engine import ReActEngine
from .reflexion import ReflexionEngine
from .step_back import StepBackEngine
from .cove import CoVEEngine
from .cod import CoDEngine
from .least_to_most import LeastToMostEngine
from .structured_output import StructuredOutputEngine
from .persona_framing import PersonaFraming
from .context_anchoring import ContextAnchoring
from .meta_prompting import MetaPrompting
from .contrastive_decoding import ContrastiveDecoding

__all__ = [
    # Base
    "ReasoningEngine",
    "EngineRegistry",
    "ContextManager",
    "ContextEntry",
    "create_engine",
    "DummyReasoningEngine",
    # Phase 3 Engines
    "CoTEngine",
    "ZeroShotCoTEngine",
    "AutoCoTEngine",
    "ToTEngine",
    "GoTEngine",
    "SoTEngine",
    "ReActEngine",
    "ReflexionEngine",
    "StepBackEngine",
    "CoVEEngine",
    "CoDEngine",
    "LeastToMostEngine",
    "StructuredOutputEngine",
    "PersonaFraming",
    "ContextAnchoring",
    "MetaPrompting",
    "ContrastiveDecoding",
]

# Auto-register all engines
EngineRegistry.register("cot", CoTEngine)
EngineRegistry.register("zero_shot_cot", ZeroShotCoTEngine)
EngineRegistry.register("auto_cot", AutoCoTEngine)
EngineRegistry.register("tot", ToTEngine)
EngineRegistry.register("got", GoTEngine)
EngineRegistry.register("sot", SoTEngine)
EngineRegistry.register("react", ReActEngine)
EngineRegistry.register("reflexion", ReflexionEngine)
EngineRegistry.register("step_back", StepBackEngine)
EngineRegistry.register("cove", CoVEEngine)
EngineRegistry.register("cod", CoDEngine)
EngineRegistry.register("least_to_most", LeastToMostEngine)
EngineRegistry.register("structured_output", StructuredOutputEngine)
EngineRegistry.register("persona_framing", PersonaFraming)
EngineRegistry.register("context_anchoring", ContextAnchoring)
EngineRegistry.register("meta_prompting", MetaPrompting)
EngineRegistry.register("contrastive_decoding", ContrastiveDecoding)
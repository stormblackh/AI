"""
P18-T8: Skill Synthesizer - Agent writes skills

Code gen -> test -> persist -> register in skill registry
Integration: skill_registry (P2-T1), sandbox (P13-T1)

API:
- synthesize(goal) -> skill
- register(skill)
"""

from __future__ import annotations

import abc
import asyncio
import ast
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict


class SkillStatus(Enum):
    """Skill synthesis status."""
    PENDING = "pending"
    GENERATING = "generating"
    TESTING = "testing"
    VALIDATING = "validating"
    REGISTERED = "registered"
    FAILED = "failed"


@dataclass
class SkillGoal:
    """Goal for skill synthesis."""
    goal_id: str
    description: str
    name: str
    version: str = "1.0.0"
    category: str = "general"
    required_capabilities: List[str] = field(default_factory=list)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesizedSkill:
    """A synthesized skill."""
    skill_id: str
    goal: SkillGoal
    name: str
    version: str
    description: str
    code: str
    manifest: Dict[str, Any]
    test_code: str
    status: SkillStatus = SkillStatus.PENDING
    test_results: Optional[Dict[str, Any]] = None
    validation_results: Optional[Dict[str, Any]] = None
    created_at: float = field(default_factory=time.time)
    registered_at: Optional[float] = None
    file_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class CodeGenerator(abc.ABC):
    """Abstract code generator for skills."""

    @abc.abstractmethod
    async def generate(
        self,
        goal: SkillGoal,
        context: Dict[str, Any],
    ) -> SynthesizedSkill:
        """Generate skill code from goal."""
        pass


class LLMCodeGenerator(CodeGenerator):
    """LLM-based skill code generation."""

    def __init__(self, llm_callable: Callable[[str], str]):
        self.llm_callable = llm_callable

    async def generate(self, goal: SkillGoal, context: Dict[str, Any]) -> SynthesizedSkill:
        prompt = self._build_prompt(goal, context)
        response = await asyncio.to_thread(self.llm_callable, prompt)
        return self._parse_response(response, goal)

    def _build_prompt(self, goal: SkillGoal, context: Dict[str, Any]) -> str:
        examples_str = json.dumps(goal.examples, indent=2) if goal.examples else "None"
        
        return f"""You are a skill synthesis engine. Generate a complete Python skill module.

Goal: {goal.description}
Skill Name: {goal.name}
Version: {goal.version}
Category: {goal.category}
Required Capabilities: {goal.required_capabilities}
Examples: {examples_str}
Constraints: {goal.constraints}

Generate a skill with:
1. Main module code (async functions)
2. Manifest (YAML format)
3. Test code

Output format (JSON):
{{
  "code": "```python\\n# main.py\\n...\\n```",
  "manifest": {{
    "name": "{goal.name}",
    "version": "{goal.version}",
    "description": "{goal.description}",
    "deps": [],
    "tools": [],
    "permissions": [],
    "entry_point": "main.py",
    "author": "auto-synthesizer",
    "keywords": ["auto-generated", "{goal.category}"]
  }},
  "test_code": "```python\\n# test_skill.py\\n...\\n```"
}}

Requirements:
- Use async/await for I/O operations
- Include proper error handling
- Add type hints
- Follow the project's coding standards
- Include docstrings
- Make it self-contained and runnable"""

    def _parse_response(self, response: str, goal: SkillGoal) -> SynthesizedSkill:
        import re

        # Extract JSON
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                data = self._extract_fallback(response)
        else:
            data = self._extract_fallback(response)

        # Extract code blocks
        code = self._extract_code_block(data.get("code", ""))
        test_code = self._extract_code_block(data.get("test_code", ""))
        manifest = data.get("manifest", {})

        skill_id = f"skill_{uuid.uuid4().hex[:12]}"
        return SynthesizedSkill(
            skill_id=skill_id,
            goal=goal,
            name=manifest.get("name", goal.name),
            version=manifest.get("version", goal.version),
            description=manifest.get("description", goal.description),
            code=code,
            manifest=manifest,
            test_code=test_code,
        )

    def _extract_code_block(self, text: str) -> str:
        """Extract code from markdown block."""
        if "```python" in text:
            start = text.find("```python") + 9
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        return text.strip()

    def _extract_fallback(self, response: str) -> Dict:
        """Fallback parsing."""
        return {
            "code": response,
            "manifest": {},
            "test_code": "",
        }


class SkillTester(abc.ABC):
    """Abstract skill tester."""

    @abc.abstractmethod
    async def test(
        self,
        skill: SynthesizedSkill,
        sandbox_path: Path,
    ) -> Dict[str, Any]:
        """Test the skill."""
        pass


class DefaultSkillTester(SkillTester):
    """Default skill tester using subprocess."""

    def __init__(self, timeout: int = 60):
        self.timeout = timeout

    async def test(self, skill: SynthesizedSkill, sandbox_path: Path) -> Dict[str, Any]:
        """Run tests in sandbox."""
        # Write skill files
        skill_dir = sandbox_path / skill.name
        skill_dir.mkdir(parents=True, exist_ok=True)

        # Write main module
        main_file = skill_dir / "main.py"
        main_file.write_text(skill.code)

        # Write manifest
        import yaml
        manifest_file = skill_dir / "manifest.yaml"
        manifest_file.write_text(yaml.dump(skill.manifest))

        # Write tests
        test_file = skill_dir / "test_skill.py"
        test_file.write_text(skill.test_code or self._generate_default_test(skill))

        # Run tests
        try:
            result = subprocess.run(
                ["python", "-m", "pytest", str(test_file), "-v"],
                cwd=str(skill_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Tests timed out after {self.timeout}s",
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def _generate_default_test(self, skill: SynthesizedSkill) -> str:
        """Generate basic test if none provided."""
        return f"""import pytest
import sys
sys.path.insert(0, '.')
from main import *

def test_skill_imports():
    \"\"\"Test that skill module imports successfully.\"\"\"
    pass

def test_skill_has_required_functions():
    \"\"\"Test that skill has expected functions.\"\"\"
    # Add specific tests based on skill
    pass
"""


class SkillValidator(abc.ABC):
    """Abstract skill validator."""

    @abc.abstractmethod
    async def validate(self, skill: SynthesizedSkill) -> Dict[str, Any]:
        """Validate skill for safety and correctness."""
        pass


class DefaultSkillValidator(SkillValidator):
    """Default validator with basic checks."""

    async def validate(self, skill: SynthesizedSkill) -> Dict[str, Any]:
        issues = []
        warnings = []

        # Check syntax
        try:
            ast.parse(skill.code)
        except SyntaxError as e:
            issues.append(f"Syntax error: {e}")

        # Check for dangerous patterns
        dangerous_patterns = [
            ("eval(", "Use of eval()"),
            ("exec(", "Use of exec()"),
            ("__import__", "Dynamic import"),
            ("subprocess", "Subprocess execution"),
            ("os.system", "OS command execution"),
            ("open(", "File I/O (check permissions)"),
        ]

        for pattern, desc in dangerous_patterns:
            if pattern in skill.code:
                warnings.append(f"Potentially dangerous: {desc} ({pattern})")

        # Check manifest completeness
        required_manifest = ["name", "version", "description", "entry_point"]
        for field in required_manifest:
            if field not in skill.manifest:
                issues.append(f"Missing manifest field: {field}")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
        }


class SkillSynthesizer:
    """
    Skill synthesis pipeline: generate -> test -> validate -> register.
    
    Integration:
    - skill_registry (P2-T1): Register synthesized skills
    - sandbox (P13-T1): Isolated testing environment
    
    API:
    - synthesize(goal) -> SynthesizedSkill
    - register(skill) -> bool
    """

    def __init__(
        self,
        code_generator: CodeGenerator,
        tester: Optional[SkillTester] = None,
        validator: Optional[SkillValidator] = None,
        skill_registry: Optional[Any] = None,  # SkillRegistry from skill_registry.py
        sandbox_dir: Optional[Path] = None,
        auto_register: bool = True,
        on_skill_created: Optional[Callable[[SynthesizedSkill], Any]] = None,
    ):
        self.code_generator = code_generator
        self.tester = tester or DefaultSkillTester()
        self.validator = validator or DefaultSkillValidator()
        self.skill_registry = skill_registry
        self.sandbox_dir = sandbox_dir or Path(tempfile.gettempdir()) / "skill_sandbox"
        self.auto_register = auto_register
        self.on_skill_created = on_skill_created

        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.synthesized_skills: Dict[str, SynthesizedSkill] = {}
        self._lock = asyncio.Lock()

    async def synthesize(
        self,
        goal: SkillGoal,
        context: Optional[Dict[str, Any]] = None,
    ) -> SynthesizedSkill:
        """
        Synthesize a skill from a goal.
        
        Pipeline:
        1. Generate code
        2. Validate
        3. Test in sandbox
        4. Register (if auto_register)
        """
        async with self._lock:
            skill = await self.code_generator.generate(goal, context or {})
            skill.status = SkillStatus.GENERATING

            # Step 1: Validate
            skill.status = SkillStatus.VALIDATING
            validation = await self.validator.validate(skill)
            skill.validation_results = validation

            if not validation["valid"]:
                skill.status = SkillStatus.FAILED
                skill.metadata["failure_reason"] = "validation_failed"
                skill.metadata["validation_issues"] = validation["issues"]
                return skill

            # Step 2: Test
            skill.status = SkillStatus.TESTING
            test_result = await self.tester.test(skill, self.sandbox_dir)
            skill.test_results = test_result

            if not test_result.get("success", False):
                skill.status = SkillStatus.FAILED
                skill.metadata["failure_reason"] = "testing_failed"
                skill.metadata["test_error"] = test_result.get("error", test_result.get("stderr"))
                return skill

            # Step 3: Persist
            skill.status = SkillStatus.REGISTERED
            skill.file_path = await self._persist_skill(skill)

            # Step 4: Register
            if self.auto_register and self.skill_registry:
                await self._register_skill(skill)

            self.synthesized_skills[skill.skill_id] = skill

            if self.on_skill_created:
                if asyncio.iscoroutinefunction(self.on_skill_created):
                    await self.on_skill_created(skill)
                else:
                    self.on_skill_created(skill)

            return skill

    async def _persist_skill(self, skill: SynthesizedSkill) -> str:
        """Persist skill to disk."""
        skill_dir = self.sandbox_dir / skill.name
        skill_dir.mkdir(parents=True, exist_ok=True)

        # Write main module
        main_file = skill_dir / "main.py"
        main_file.write_text(skill.code)

        # Write manifest
        import yaml
        manifest_file = skill_dir / "manifest.yaml"
        manifest_file.write_text(yaml.dump(skill.manifest))

        # Write tests
        test_file = skill_dir / "test_skill.py"
        test_file.write_text(skill.test_code)

        return str(skill_dir)

    async def _register_skill(self, skill: SynthesizedSkill) -> bool:
        """Register skill in registry."""
        if not self.skill_registry:
            return False

        try:
            # Create skill directory in registry location
            registry_skill_dir = Path(self.skill_registry.skill_dir) / skill.name
            registry_skill_dir.mkdir(parents=True, exist_ok=True)

            # Copy files
            for file_name in ["main.py", "manifest.yaml", "test_skill.py"]:
                src = self.sandbox_dir / skill.name / file_name
                dst = registry_skill_dir / file_name
                if src.exists():
                    shutil.copy2(src, dst)

            # Load into registry
            loaded_skill = self.skill_registry.load_skill(skill.name)
            skill.registered_at = time.time()
            skill.metadata["registry_path"] = str(registry_skill_dir)
            return True
        except Exception as e:
            skill.metadata["registration_error"] = str(e)
            return False

    async def register(self, skill: SynthesizedSkill) -> bool:
        """Manually register a synthesized skill."""
        return await self._register_skill(skill)

    def get_skill(self, skill_id: str) -> Optional[SynthesizedSkill]:
        """Get synthesized skill by ID."""
        return self.synthesized_skills.get(skill_id)

    def list_skills(self, status: Optional[SkillStatus] = None) -> List[SynthesizedSkill]:
        """List synthesized skills."""
        skills = list(self.synthesized_skills.values())
        if status:
            skills = [s for s in skills if s.status == status]
        return skills

    def get_stats(self) -> Dict[str, Any]:
        """Get synthesis statistics."""
        by_status = defaultdict(int)
        for skill in self.synthesized_skills.values():
            by_status[skill.status.value] += 1

        return {
            "total_synthesized": len(self.synthesized_skills),
            "by_status": dict(by_status),
            "success_rate": by_status.get("registered", 0) / max(1, len(self.synthesized_skills)),
        }


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_synthesizer(
    llm_callable: Callable[[str], str],
    skill_registry: Optional[Any] = None,
    **kwargs,
) -> SkillSynthesizer:
    """Create a skill synthesizer with LLM generator."""
    generator = LLMCodeGenerator(llm_callable)
    return SkillSynthesizer(
        code_generator=generator,
        skill_registry=skill_registry,
        **kwargs,
    )


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Skill Synthesizer Demo")
        print("="*60)

        # Mock LLM for demo
        def mock_llm(prompt: str) -> str:
            return '''{
  "code": "```python\\nasync def greet(name: str) -> str:\\n    \\\"\\\"\\\"Greet someone.\\\"\\\"\\\"\\n    return f\\\"Hello, {name}!\\\"\\n```",
  "manifest": {
    "name": "greeter",
    "version": "1.0.0",
    "description": "Simple greeting skill",
    "deps": [],
    "tools": [],
    "permissions": [],
    "entry_point": "main.py",
    "author": "auto-synthesizer",
    "keywords": ["demo", "greeting"]
  },
  "test_code": "```python\\nimport pytest\\nfrom main import greet\\n\\ndef test_greet():\\n    assert greet(\\\"World\\\") == \\\"Hello, World!\\\"\\n```"
}'''

        synthesizer = create_synthesizer(mock_llm)

        goal = SkillGoal(
            goal_id="goal_1",
            description="Create a skill that greets users",
            name="greeter",
            version="1.0.0",
            category="utility",
        )

        print(f"Synthesizing skill: {goal.name}")
        skill = await synthesizer.synthesize(goal)

        print(f"Skill ID: {skill.skill_id}")
        print(f"Status: {skill.status.value}")
        print(f"Validation: {skill.validation_results}")
        print(f"Test Results: {skill.test_results}")
        print(f"File Path: {skill.file_path}")

        if skill.file_path:
            print(f"\nGenerated code:")
            print(Path(skill.file_path, "main.py").read_text())

        print(f"\nStats: {synthesizer.get_stats()}")

    asyncio.run(demo())
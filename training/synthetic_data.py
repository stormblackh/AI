"""
Synthetic Data Module - Phase 7 Task 13
Rejection sampling, synthetic generation (self-instruct, evol-instruct).
"""

from __future__ import annotations

import json
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


class GenerationStrategy(Enum):
    """Synthetic data generation strategies."""
    SELF_INSTRUCT = "self_instruct"          # Self-Instruct (Wang et al.)
    EVOL_INSTRUCT = "evol_instruct"          # Evol-Instruct (WizardLM)
    REJECTION_SAMPLING = "rejection_sampling"  # Best-of-N with reward model
    BACKTRANSLATION = "backtranslation"       # Back-translation augmentation
    TEMPLATE_BASED = "template_based"         # Template-based generation
    CHAIN_OF_THOUGHT = "chain_of_thought"    # CoT distillation
    PERSONA_BASED = "persona_based"           # Persona-driven generation


class EvolutionStrategy(Enum):
    """Evol-Instruct evolution strategies."""
    DEEPENING = "deepening"           # Make more complex
    BREADTH = "breadth"               # Add constraints/conditions
    REASONING = "reasoning"           # Add reasoning steps
    CONSTRAINT = "constraint"         # Add constraints
    COMPLEXITY = "complexity"         # Increase complexity
    IN_CONTEXT = "in_context"         # Add in-context examples


@dataclass
class SyntheticDataConfig:
    """Configuration for synthetic data generation."""
    strategy: GenerationStrategy = GenerationStrategy.SELF_INSTRUCT
    evolution_strategy: EvolutionStrategy = EvolutionStrategy.DEEPENING

    # Model for generation
    generator_model: str = "gpt-4"  # or local model path
    generator_config: dict = field(default_factory=lambda: {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 2048,
    })

    # Rejection sampling
    reward_model: Optional[str] = None
    reward_threshold: float = 0.7
    max_rejection_attempts: int = 5
    num_candidates: int = 4  # Best-of-N

    # Self-Instruct
    seed_tasks_path: Optional[str] = None
    num_instructions: int = 1000
    min_instruction_length: int = 50
    max_instruction_length: int = 2000

    # Evol-Instruct
    num_evolutions: int = 3
    evolution_temperature: float = 0.7

    # Quality control
    deduplicate: bool = True
    similarity_threshold: float = 0.8
    quality_filters: list[str] = field(default_factory=list)

    # Output
    output_path: str = "./synthetic_data.jsonl"
    batch_size: int = 32

    # Callbacks
    on_generated: Optional[Callable[[dict], None]] = None
    on_filtered: Optional[Callable[[dict, str], None]] = None


@dataclass
class Instruction:
    """Instruction data structure."""
    instruction: str
    input: str = ""
    output: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            **self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Instruction":
        return cls(
            instruction=data.get("instruction", ""),
            input=data.get("input", ""),
            output=data.get("output", ""),
            metadata={k: v for k, v in data.items()
                      if k not in ["instruction", "input", "output"]},
        )


class BaseGenerator(ABC):
    """Abstract base generator."""

    @abstractmethod
    def generate(self, prompt: str, config: dict) -> str:
        pass

    @abstractmethod
    def generate_batch(self, prompts: list[str], config: dict) -> list[str]:
        pass


class OpenAIGenerator(BaseGenerator):
    """OpenAI API generator."""

    def __init__(self, model: str = "gpt-4"):
        self.model = model
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise RuntimeError("openai not installed. Install with: pip install openai")
            self._client = OpenAI()

    def generate(self, prompt: str, config: dict) -> str:
        self._ensure_client()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.get("temperature", 0.7),
            top_p=config.get("top_p", 0.9),
            max_tokens=config.get("max_tokens", 2048),
        )
        return response.choices[0].message.content

    def generate_batch(self, prompts: list[str], config: dict) -> list[str]:
        # OpenAI doesn't support true batch, so sequential
        return [self.generate(p, config) for p in prompts]


class LocalGenerator(BaseGenerator):
    """Local HF model generator."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None
        self._tokenizer = None

    def _ensure_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError:
                raise RuntimeError("transformers not installed")

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )

    def generate(self, prompt: str, config: dict) -> str:
        self._ensure_model()
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=config.get("max_tokens", 2048),
                temperature=config.get("temperature", 0.7),
                top_p=config.get("top_p", 0.9),
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        response = self._tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response

    def generate_batch(self, prompts: list[str], config: dict) -> list[str]:
        self._ensure_model()
        inputs = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=config.get("max_tokens", 2048),
                temperature=config.get("temperature", 0.7),
                top_p=config.get("top_p", 0.9),
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        responses = []
        for i, out in enumerate(outputs):
            response = self._tokenizer.decode(out[inputs.input_ids.shape[1]:], skip_special_tokens=True)
            responses.append(response)
        return responses


class RewardModel:
    """Reward model for rejection sampling."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None
        self._tokenizer = None

    def _ensure_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError:
                raise RuntimeError("transformers not installed")

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )

    def score(self, instruction: str, output: str) -> float:
        self._ensure_model()
        text = f"Instruction: {instruction}\nOutput: {output}"
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self._model.device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
            score = torch.sigmoid(logits).item()

        return score

    def score_batch(self, instructions: list[str], outputs: list[str]) -> list[float]:
        return [self.score(inst, out) for inst, out in zip(instructions, outputs)]


class SelfInstructGenerator:
    """Self-Instruct style generation (Wang et al. 2022)."""

    def __init__(self, config: SyntheticDataConfig, generator: BaseGenerator):
        self.config = config
        self.generator = generator
        self.seed_instructions: list[Instruction] = []

    def load_seed_tasks(self, path: str):
        """Load seed tasks from file."""
        with open(path, 'r') as f:
            for line in f:
                data = json.loads(line)
                self.seed_instructions.append(Instruction.from_dict(data))

    def generate_instructions(self, num: int) -> list[Instruction]:
        """Generate new instructions using seed tasks."""
        if not self.seed_instructions:
            raise ValueError("No seed tasks loaded")

        instructions = []
        prompt_template = self._get_prompt_template()

        for _ in range(num):
            # Sample seed tasks for in-context examples
            seeds = random.sample(self.seed_instructions, min(8, len(self.seed_instructions)))
            examples = "\n\n".join([self._format_example(s) for s in seeds])

            prompt = prompt_template.format(examples=examples)
            response = self.generator.generate(prompt, self.config.generator_config)

            # Parse generated instruction
            instruction = self._parse_response(response)
            if instruction and self._validate_instruction(instruction):
                instructions.append(instruction)

                if self.config.on_generated:
                    self.config.on_generated(instruction.to_dict())

        return instructions

    def _get_prompt_template(self) -> str:
        return """Generate a new instruction following the examples below. The instruction should be diverse and cover different topics.

{examples}

New instruction:"""

    def _format_example(self, inst: Instruction) -> str:
        parts = [f"Instruction: {inst.instruction}"]
        if inst.input:
            parts.append(f"Input: {inst.input}")
        parts.append(f"Output: {inst.output}")
        return "\n".join(parts)

    def _parse_response(self, response: str) -> Optional[Instruction]:
        # Simple parsing - in practice would be more robust
        lines = response.strip().split('\n')
        instruction = ""
        input_text = ""
        output = ""

        for line in lines:
            if line.startswith("Instruction:"):
                instruction = line.replace("Instruction:", "").strip()
            elif line.startswith("Input:"):
                input_text = line.replace("Input:", "").strip()
            elif line.startswith("Output:"):
                output = line.replace("Output:", "").strip()

        if instruction:
            return Instruction(instruction=instruction, input=input_text, output=output)
        return None

    def _validate_instruction(self, inst: Instruction) -> bool:
        if len(inst.instruction) < self.config.min_instruction_length:
            return False
        if len(inst.instruction) > self.config.max_instruction_length:
            return False
        return True


class EvolInstructGenerator:
    """Evol-Instruct style generation (WizardLM)."""

    def __init__(self, config: SyntheticDataConfig, generator: BaseGenerator):
        self.config = config
        self.generator = generator

    def evolve(self, instruction: Instruction) -> list[Instruction]:
        """Evolve an instruction through multiple rounds."""
        evolved = [instruction]
        current = instruction

        for i in range(self.config.num_evolutions):
            strategy = self._select_strategy()
            prompt = self._build_evolution_prompt(current, strategy)
            response = self.generator.generate(
                prompt,
                {**self.config.generator_config, "temperature": self.config.evolution_temperature}
            )

            new_inst = self._parse_evolution(response, current, strategy)
            if new_inst:
                evolved.append(new_inst)
                current = new_inst

        return evolved

    def _select_strategy(self) -> EvolutionStrategy:
        strategies = [
            EvolutionStrategy.DEEPENING,
            EvolutionStrategy.BREADTH,
            EvolutionStrategy.REASONING,
            EvolutionStrategy.CONSTRAINT,
            EvolutionStrategy.COMPLEXITY,
        ]
        weights = [0.3, 0.2, 0.2, 0.15, 0.15]
        return random.choices(strategies, weights=weights)[0]

    def _build_evolution_prompt(self, inst: Instruction, strategy: EvolutionStrategy) -> str:
        base = f"Instruction: {inst.instruction}\n"
        if inst.input:
            base += f"Input: {inst.input}\n"
        base += f"Output: {inst.output}\n\n"

        prompts = {
            EvolutionStrategy.DEEPENING:
                "Make this instruction more complex and require deeper reasoning. Add more steps or constraints.",
            EvolutionStrategy.BREADTH:
                "Add more conditions or constraints to this instruction. Make it cover more edge cases.",
            EvolutionStrategy.REASONING:
                "Rewrite this instruction to explicitly require step-by-step reasoning in the output.",
            EvolutionStrategy.CONSTRAINT:
                "Add specific constraints to this instruction (e.g., word limit, format, style).",
            EvolutionStrategy.COMPLEXITY:
                "Increase the complexity of this instruction. Combine multiple tasks or add multi-step requirements.",
        }

        return base + prompts[strategy] + "\n\nEvolved instruction:"

    def _parse_evolution(self, response: str, original: Instruction, strategy: EvolutionStrategy) -> Optional[Instruction]:
        # Parse evolved instruction
        lines = response.strip().split('\n')
        instruction = ""
        input_text = original.input
        output = ""

        for line in lines:
            if line.startswith("Instruction:"):
                instruction = line.replace("Instruction:", "").strip()
            elif line.startswith("Input:"):
                input_text = line.replace("Input:", "").strip()
            elif line.startswith("Output:"):
                output = line.replace("Output:", "").strip()

        if instruction and instruction != original.instruction:
            return Instruction(
                instruction=instruction,
                input=input_text,
                output=output,
                metadata={
                    **original.metadata,
                    "evolved_from": original.instruction,
                    "strategy": strategy.value,
                }
            )
        return None


class RejectionSampler:
    """Rejection sampling with reward model."""

    def __init__(self, config: SyntheticDataConfig, generator: BaseGenerator, reward_model: RewardModel):
        self.config = config
        self.generator = generator
        self.reward_model = reward_model

    def sample(self, prompt: str) -> Optional[Instruction]:
        """Generate and filter candidates using reward model."""
        best_instruction = None
        best_score = -1

        for attempt in range(self.config.max_rejection_attempts):
            # Generate N candidates
            prompts = [prompt] * self.config.num_candidates
            responses = self.generator.generate_batch(prompts, self.config.generator_config)

            # Score each candidate
            for response in responses:
                instruction = self._parse_response(response)
                if instruction:
                    score = self.reward_model.score(instruction.instruction, instruction.output)
                    if score > best_score:
                        best_score = score
                        best_instruction = instruction

                    if score >= self.config.reward_threshold:
                        return instruction

        if best_instruction and self.config.on_filtered:
            self.config.on_filtered(best_instruction.to_dict(), f"best_score_{best_score:.3f}")

        return best_instruction if best_score >= self.config.reward_threshold * 0.8 else None

    def _parse_response(self, response: str) -> Optional[Instruction]:
        lines = response.strip().split('\n')
        instruction = ""
        input_text = ""
        output = ""

        for line in lines:
            if line.startswith("Instruction:"):
                instruction = line.replace("Instruction:", "").strip()
            elif line.startswith("Input:"):
                input_text = line.replace("Input:", "").strip()
            elif line.startswith("Output:"):
                output = line.replace("Output:", "").strip()

        if instruction:
            return Instruction(instruction=instruction, input=input_text, output=output)
        return None


class SyntheticDataGenerator:
    """Main synthetic data generator orchestrator."""

    def __init__(self, config: SyntheticDataConfig):
        self.config = config
        self.generator = self._create_generator()
        self.self_instruct = SelfInstructGenerator(config, self.generator)
        self.evol_instruct = EvolInstructGenerator(config, self.generator)
        self.rejection_sampler: Optional[RejectionSampler] = None

        if config.reward_model:
            self.rejection_sampler = RejectionSampler(
                config, self.generator, RewardModel(config.reward_model)
            )

    def _create_generator(self) -> BaseGenerator:
        if self.config.generator_model.startswith("gpt-"):
            return OpenAIGenerator(self.config.generator_model)
        else:
            return LocalGenerator(self.config.generator_model)

    def generate(self) -> list[Instruction]:
        """Generate synthetic data based on strategy."""
        if self.config.strategy == GenerationStrategy.SELF_INSTRUCT:
            return self._generate_self_instruct()
        elif self.config.strategy == GenerationStrategy.EVOL_INSTRUCT:
            return self._generate_evol_instruct()
        elif self.config.strategy == GenerationStrategy.REJECTION_SAMPLING:
            return self._generate_rejection_sampling()
        else:
            raise ValueError(f"Strategy {self.config.strategy} not implemented")

    def _generate_self_instruct(self) -> list[Instruction]:
        if self.config.seed_tasks_path:
            self.self_instruct.load_seed_tasks(self.config.seed_tasks_path)

        instructions = self.self_instruct.generate_instructions(self.config.num_instructions)
        return self._post_process(instructions)

    def _generate_evol_instruct(self) -> list[Instruction]:
        if not self.config.seed_tasks_path:
            raise ValueError("Evol-Instruct requires seed tasks")

        self.self_instruct.load_seed_tasks(self.config.seed_tasks_path)
        all_instructions = []

        for seed in self.self_instruct.seed_instructions:
            evolved = self.evol_instruct.evolve(seed)
            all_instructions.extend(evolved)

        return self._post_process(all_instructions[:self.config.num_instructions])

    def _generate_rejection_sampling(self) -> list[Instruction]:
        if not self.rejection_sampler:
            raise ValueError("Rejection sampling requires reward model")

        instructions = []
        prompt = "Generate a high-quality instruction-following example."

        while len(instructions) < self.config.num_instructions:
            inst = self.rejection_sampler.sample(prompt)
            if inst:
                instructions.append(inst)

        return self._post_process(instructions)

    def _post_process(self, instructions: list[Instruction]) -> list[Instruction]:
        # Deduplicate
        if self.config.deduplicate:
            instructions = self._deduplicate(instructions)

        # Quality filters
        for filter_name in self.config.quality_filters:
            instructions = self._apply_filter(instructions, filter_name)

        return instructions

    def _deduplicate(self, instructions: list[Instruction]) -> list[Instruction]:
        # Simple deduplication by instruction text
        seen = set()
        unique = []
        for inst in instructions:
            key = inst.instruction.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(inst)
        return unique

    def _apply_filter(self, instructions: list[Instruction], filter_name: str) -> list[Instruction]:
        # Placeholder for quality filters
        return instructions

    def save(self, instructions: list[Instruction], path: Optional[str] = None):
        """Save generated instructions to file."""
        output_path = Path(path or self.config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for inst in instructions:
                f.write(json.dumps(inst.to_dict()) + '\n')


def create_synthetic_generator(
    strategy: GenerationStrategy = GenerationStrategy.SELF_INSTRUCT,
    generator_model: str = "gpt-4",
    **kwargs,
) -> SyntheticDataGenerator:
    """Factory function to create a SyntheticDataGenerator."""
    config = SyntheticDataConfig(
        strategy=strategy,
        generator_model=generator_model,
        **kwargs,
    )
    return SyntheticDataGenerator(config)
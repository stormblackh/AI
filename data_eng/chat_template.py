"""
P14-T6: Model-Specific Chat Templates

Jinja2-based chat templates with special tokens and tool calling formats.
Built-in: Llama-3, Qwen, Mistral, Yi, Phi, Gemma, custom.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from jinja2 import Environment, BaseLoader, Template


class Role(Enum):
    """Message roles."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    FUNCTION = "function"  # Legacy OpenAI


@dataclass
class Message:
    """Chat message."""
    role: Role | str
    content: str
    name: str | None = None  # For tool/function calls
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None  # For tool responses

    def __post_init__(self):
        if isinstance(self.role, str):
            self.role = Role(self.role.lower())


@dataclass
class Tool:
    """Tool/function definition."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    required: list[str] = field(default_factory=list)


class ChatTemplate:
    """Jinja2 chat template with special tokens."""

    def __init__(
        self,
        template_str: str,
        special_tokens: dict[str, str] | None = None,
        tool_format: str = "json",  # "json", "xml", "function_calling"
    ):
        """
        Initialize chat template.

        Args:
            template_str: Jinja2 template string
            special_tokens: Dict of special token names -> token strings
            tool_format: Tool calling format
        """
        self.template = Environment(loader=BaseLoader()).from_string(template_str)
        self.special_tokens = special_tokens or {}
        self.tool_format = tool_format

    def render(self, messages: list[Message], tools: list[Tool] | None = None, **kwargs) -> str:
        """Render messages to prompt string."""
        # Convert messages to dict format for template
        msg_dicts = []
        for msg in messages:
            d = {"role": msg.role.value, "content": msg.content}
            if msg.name:
                d["name"] = msg.name
            if msg.tool_calls:
                d["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                d["tool_call_id"] = msg.tool_call_id
            msg_dicts.append(d)

        tool_dicts = []
        if tools:
            for tool in tools:
                tool_dicts.append({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                    "required": tool.required,
                })

        return self.template.render(
            messages=msg_dicts,
            tools=tool_dicts,
            special_tokens=self.special_tokens,
            **kwargs,
        )


class ChatTemplateManager:
    """
    Manages chat templates for different models.
    """

    # Built-in templates
    _TEMPLATES: dict[str, ChatTemplate] = {}

    def __init__(self):
        self._register_builtin_templates()

    def _register_builtin_templates(self) -> None:
        """Register built-in model templates."""

        # Llama-3 template
        llama3_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}<<SYS>>
{{ message.content }}
<</SYS>>
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}[INST] {{ message.content }} [/INST]
{% elif message.role == 'assistant' %}{{ message.content }}{{ special_tokens.eos_token }}
{% elif message.role == 'tool' %}{{ special_tokens.bos_token }}[TOOL_RESULT] {{ message.content }} [/TOOL_RESULT]
{% endif %}
{% endfor %}"""

        self._TEMPLATES["llama-3"] = ChatTemplate(
            llama3_template,
            special_tokens={
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|end_of_text|>",
                "pad_token": "<|pad|>",
            },
            tool_format="json",
        )

        # Llama-3.1 with tool calling
        llama31_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}<<SYS>>
{{ message.content }}
<</SYS>>
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}[INST] {{ message.content }} [/INST]
{% elif message.role == 'assistant' %}
{% if message.tool_calls %}
{{ special_tokens.bos_token }}[TOOL_CALLS]
{% for call in message.tool_calls %}
{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}
{% endfor %}
[/TOOL_CALLS]
{% else %}
{{ message.content }}
{% endif %}
{{ special_tokens.eos_token }}
{% elif message.role == 'tool' %}{{ special_tokens.bos_token }}[TOOL_RESULT] {{ message.content }} [/TOOL_RESULT]
{% endif %}
{% endfor %}"""

        self._TEMPLATES["llama-3.1"] = ChatTemplate(
            llama31_template,
            special_tokens={
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|end_of_text|>",
                "pad_token": "<|pad|>",
            },
            tool_format="json",
        )

        # Qwen template
        qwen_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.im_start }}system
{{ message.content }}{{ special_tokens.im_end }}
{% elif message.role == 'user' %}{{ special_tokens.im_start }}user
{{ message.content }}{{ special_tokens.im_end }}
{% elif message.role == 'assistant' %}{{ special_tokens.im_start }}assistant
{% if message.tool_calls %}
{% for call in message.tool_calls %}
{{ special_tokens.tool_calls_begin }}
{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}
{{ special_tokens.tool_calls_end }}
{% endfor %}
{% else %}
{{ message.content }}
{% endif %}
{{ special_tokens.im_end }}
{% elif message.role == 'tool' %}{{ special_tokens.im_start }}tool
{{ message.content }}{{ special_tokens.im_end }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}{{ special_tokens.im_start }}assistant
{% endif %}"""

        self._TEMPLATES["qwen"] = ChatTemplate(
            qwen_template,
            special_tokens={
                "im_start": "<|im_start|>",
                "im_end": "<|im_end|>",
                "tool_calls_begin": "<|tool_calls_begin|>",
                "tool_calls_end": "<|tool_calls_end|>",
            },
            tool_format="json",
        )

        # Mistral template
        mistral_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}[INST] <<SYS>>
{{ message.content }}
<</SYS>> [/INST]
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}[INST] {{ message.content }} [/INST]
{% elif message.role == 'assistant' %}{{ message.content }}{{ special_tokens.eos_token }}
{% elif message.role == 'tool' %}{{ special_tokens.bos_token }}[TOOL_RESULT] {{ message.content }} [/TOOL_RESULT]
{% endif %}
{% endfor %}"""

        self._TEMPLATES["mistral"] = ChatTemplate(
            mistral_template,
            special_tokens={
                "bos_token": "<s>",
                "eos_token": "</s>",
            },
            tool_format="json",
        )

        # Mistral with function calling (v0.3+)
        mistral_fc_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}[INST] <<SYS>>
{{ message.content }}
<</SYS>> [/INST]
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}[INST] {{ message.content }} [/INST]
{% elif message.role == 'assistant' %}
{% if message.tool_calls %}
[TOOL_CALLS]
{% for call in message.tool_calls %}
{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}
{% endfor %}
[/TOOL_CALLS]
{% else %}
{{ message.content }}
{% endif %}
{{ special_tokens.eos_token }}
{% elif message.role == 'tool' %}[TOOL_RESULT] {{ message.content }} [/TOOL_RESULT]
{% endif %}
{% endfor %}"""

        self._TEMPLATES["mistral-fc"] = ChatTemplate(
            mistral_fc_template,
            special_tokens={
                "bos_token": "<s>",
                "eos_token": "</s>",
            },
            tool_format="json",
        )

        # Yi template (similar to Llama)
        yi_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}<<SYS>>
{{ message.content }}
<</SYS>>
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}[INST] {{ message.content }} [/INST]
{% elif message.role == 'assistant' %}{{ message.content }}{{ special_tokens.eos_token }}
{% elif message.role == 'tool' %}{{ special_tokens.bos_token }}[TOOL_RESULT] {{ message.content }} [/TOOL_RESULT]
{% endif %}
{% endfor %}"""

        self._TEMPLATES["yi"] = ChatTemplate(
            yi_template,
            special_tokens={
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
            },
            tool_format="json",
        )

        # Phi-3 template
        phi3_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.system_token }}
{{ message.content }}
{% elif message.role == 'user' %}{{ special_tokens.user_token }}
{{ message.content }}
{% elif message.role == 'assistant' %}{{ special_tokens.assistant_token }}
{{ message.content }}
{% elif message.role == 'tool' %}{{ special_tokens.tool_token }}
{{ message.content }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}{{ special_tokens.assistant_token }}
{% endif %}"""

        self._TEMPLATES["phi-3"] = ChatTemplate(
            phi3_template,
            special_tokens={
                "system_token": "<|system|>\n",
                "user_token": "<|user|>\n",
                "assistant_token": "<|assistant|>\n",
                "tool_token": "<|tool|>\n",
            },
            tool_format="json",
        )

        # Gemma template
        gemma_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}<start_of_turn>system
{{ message.content }}<end_of_turn>
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}<start_of_turn>user
{{ message.content }}<end_of_turn>
{% elif message.role == 'assistant' %}<start_of_turn>model
{{ message.content }}<end_of_turn>
{% elif message.role == 'tool' %}<start_of_turn>tool
{{ message.content }}<end_of_turn>
{% endif %}
{% endfor %}
{% if add_generation_prompt %}<start_of_turn>model
{% endif %}"""

        self._TEMPLATES["gemma"] = ChatTemplate(
            gemma_template,
            special_tokens={
                "bos_token": "<bos>",
                "eos_token": "<eos>",
            },
            tool_format="json",
        )

        # Gemma with tool calling
        gemma_fc_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}<start_of_turn>system
{{ message.content }}<end_of_turn>
{% elif message.role == 'user' %}{{ special_tokens.bos_token }}<start_of_turn>user
{{ message.content }}<end_of_turn>
{% elif message.role == 'assistant' %}<start_of_turn>model
{% if message.tool_calls %}
{% for call in message.tool_calls %}
<tool_call>
{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}
</tool_call>
{% endfor %}
{% else %}
{{ message.content }}
{% endif %}
<end_of_turn>
{% elif message.role == 'tool' %}<start_of_turn>tool
{{ message.content }}<end_of_turn>
{% endif %}
{% endfor %}
{% if add_generation_prompt %}<start_of_turn>model
{% endif %}"""

        self._TEMPLATES["gemma-fc"] = ChatTemplate(
            gemma_fc_template,
            special_tokens={
                "bos_token": "<bos>",
                "eos_token": "<eos>",
            },
            tool_format="json",
        )

        # Generic OpenAI-style template
        openai_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.bos_token }}system
{{ message.content }}
{% elif message.role == 'user' %}user
{{ message.content }}
{% elif message.role == 'assistant' %}assistant
{% if message.tool_calls %}
{% for call in message.tool_calls %}
tool_call:{{ call.function.name }}({{ call.function.arguments | tojson }})
{% endfor %}
{% else %}
{{ message.content }}
{% endif %}
{% elif message.role == 'tool' %}tool
{{ message.content }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}assistant
{% endif %}"""

        self._TEMPLATES["openai"] = ChatTemplate(
            openai_template,
            special_tokens={
                "bos_token": "",
            },
            tool_format="function_calling",
        )

        # ChatML (generic)
        chatml_template = """{% for message in messages %}
{% if message.role == 'system' %}{{ special_tokens.im_start }}system
{{ message.content }}{{ special_tokens.im_end }}
{% elif message.role == 'user' %}{{ special_tokens.im_start }}user
{{ message.content }}{{ special_tokens.im_end }}
{% elif message.role == 'assistant' %}{{ special_tokens.im_start }}assistant
{{ message.content }}{{ special_tokens.im_end }}
{% elif message.role == 'tool' %}{{ special_tokens.im_start }}tool
{{ message.content }}{{ special_tokens.im_end }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}{{ special_tokens.im_start }}assistant
{% endif %}"""

        self._TEMPLATES["chatml"] = ChatTemplate(
            chatml_template,
            special_tokens={
                "im_start": "<|im_start|>",
                "im_end": "<|im_end|>",
            },
            tool_format="json",
        )

    def get_template(self, name: str) -> ChatTemplate:
        """Get a template by name."""
        name_lower = name.lower().replace("_", "-")
        if name_lower not in self._TEMPLATES:
            # Try fuzzy match
            for key in self._TEMPLATES:
                if name_lower in key or key in name_lower:
                    return self._TEMPLATES[key]
            raise ValueError(f"Template not found: {name}. Available: {list(self._TEMPLATES.keys())}")
        return self._TEMPLATES[name_lower]

    def register_template(self, name: str, template: ChatTemplate) -> None:
        """Register a custom template."""
        self._TEMPLATES[name.lower()] = template

    def format(
        self,
        messages: list[Message | dict],
        model: str,
        tools: list[Tool | dict] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        """
        Format messages using model's template.

        Args:
            messages: List of Message objects or dicts
            model: Model name (template key)
            tools: Optional list of tools
            add_generation_prompt: Whether to add generation prompt

        Returns:
            Formatted prompt string
        """
        # Convert to Message objects
        msg_objects = []
        for msg in messages:
            if isinstance(msg, dict):
                msg_objects.append(Message(**msg))
            else:
                msg_objects.append(msg)

        # Convert tools
        tool_objects = []
        if tools:
            for tool in tools:
                if isinstance(tool, dict):
                    tool_objects.append(Tool(**tool))
                else:
                    tool_objects.append(tool)

        template = self.get_template(model)
        return template.render(msg_objects, tool_objects, add_generation_prompt=add_generation_prompt)

    def parse(self, prompt: str, model: str) -> list[Message]:
        """
        Parse a prompt back into messages (best effort).

        Note: This is a heuristic parser and may not perfectly reverse the template.
        """
        template = self.get_template(model)
        special = template.special_tokens

        messages = []
        # Simple parsing based on common patterns
        # This is a simplified version - real parsing would need the template structure
        remaining = prompt

        # Try to split by known special tokens
        for token_name, token_str in special.items():
            if token_str and token_str in remaining:
                parts = remaining.split(token_str)
                # Process parts...
                pass

        # Fallback: return as single user message
        return [Message(role=Role.USER, content=prompt)]

    def list_templates(self) -> list[str]:
        """List available template names."""
        return sorted(self._TEMPLATES.keys())


# Convenience functions
def format_chat(
    messages: list[Message | dict],
    model: str,
    tools: list[Tool | dict] | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Convenience function for formatting chat."""
    manager = ChatTemplateManager()
    return manager.format(messages, model, tools, add_generation_prompt)


def parse_chat(prompt: str, model: str) -> list[Message]:
    """Convenience function for parsing chat."""
    manager = ChatTemplateManager()
    return manager.parse(prompt, model)


# Export commonly used items
__all__ = [
    "Role",
    "Message",
    "Tool",
    "ChatTemplate",
    "ChatTemplateManager",
    "format_chat",
    "parse_chat",
]
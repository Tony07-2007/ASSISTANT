"""Tool registry and built-in system/memory tools for the assistant."""

from __future__ import annotations

import json
import os
import platform
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from assistant.memory import MemoryStore


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]


class ToolRegistry:
    """Holds callable tools and formats schemas for LLM providers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, name: str, arguments: dict[str, Any] | str | None = None) -> str:
        tool = self._tools.get(name)
        if not tool:
            return f"Error: Unknown tool '{name}'."

        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return f"Error parsing arguments for '{name}': {exc}"
        else:
            args = arguments or {}

        try:
            return str(tool.handler(**args))
        except Exception as exc:
            return f"Error executing '{name}': {exc}"

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Format tools for OpenAI-compatible APIs (Groq, Ollama, etc.)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def to_gemini_tools(self) -> list[dict[str, Any]]:
        """Format tools for Google Gemini generateContent API."""
        return [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in self._tools.values()
                ]
            }
        ]


def register_builtin_tools(registry: ToolRegistry, memory: MemoryStore) -> None:
    """Register core time, system info, and memory tools."""

    def get_current_time() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")

    def get_system_info() -> str:
        disk = shutil.disk_usage(os.getcwd())
        free_gb = round(disk.free / (1024**3), 2)
        total_gb = round(disk.total / (1024**3), 2)
        return (
            f"OS: {platform.system()} {platform.release()} ({platform.machine()}), "
            f"Python: {platform.python_version()}, "
            f"Disk free: {free_gb} GB / {total_gb} GB"
        )

    def remember_fact(key: str, value: str) -> str:
        memory.set_fact(key, value)
        return f"Remembered '{key}' = '{value}'."

    def recall_facts() -> str:
        facts = memory.get_all_facts()
        if not facts:
            return "No saved facts yet."
        return "\n".join(f"- {k}: {v}" for k, v in facts.items())

    registry.register(
        Tool(
            name="get_current_time",
            description="Get the current local date and time.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=get_current_time,
        )
    )
    registry.register(
        Tool(
            name="get_system_info",
            description="Get current OS, Python version, and disk space info.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=get_system_info,
        )
    )
    registry.register(
        Tool(
            name="remember_fact",
            description="Save a persistent fact or user preference to long-term memory.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short label for the fact"},
                    "value": {"type": "string", "description": "The fact or preference to remember"},
                },
                "required": ["key", "value"],
            },
            handler=remember_fact,
        )
    )
    registry.register(
        Tool(
            name="recall_facts",
            description="Retrieve all saved facts and user preferences from long-term memory.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=recall_facts,
        )
    )

"""The Brain: LLM reasoning, memory injection, and tool-calling loop."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from assistant.config import AppConfig
from assistant.memory import MemoryStore
from assistant.tools import ToolRegistry


class Brain:
    """Routes user input through memory, LLM reasoning, and tool execution."""

    def __init__(self, config: AppConfig, memory: MemoryStore, tools: ToolRegistry) -> None:
        self.config = config
        self.memory = memory
        self.tools = tools
        self.last_provider_used: str = config.brain.provider

    def build_system_prompt(self) -> str:
        a = self.config.assistant
        facts = self.memory.get_all_facts()
        facts_block = (
            "\n".join(f"- {k}: {v}" for k, v in facts.items())
            if facts
            else "None saved yet."
        )
        return (
            f"You are {a.name}, a personal AI assistant for {a.user_name}.\n"
            f"Personality: {a.personality}.\n"
            f"Use your tools whenever the user asks for real-time info, memory, or running/scheduling pipelines.\n"
            f"Keep responses concise and natural for spoken conversation.\n\n"
            f"Known facts about {a.user_name}:\n{facts_block}"
        )

    def think(self, user_input: str, save_history: bool = True) -> str:
        """Process user input, execute any tool calls, and return the final reply."""
        history = self.memory.get_recent_messages(self.config.brain.max_history_messages)
        if save_history:
            self.memory.add_message("user", user_input)

        candidates: list[tuple[str, str]] = [
            (self.config.brain.provider, self.config.brain.model),
        ]
        fb_provider = self.config.brain.fallback_provider
        fb_model = self.config.brain.fallback_model
        if fb_provider and (fb_provider, fb_model) not in candidates:
            candidates.append((fb_provider, fb_model))
        if ("mock", "") not in [(p, "") if p == "mock" else (p, m) for p, m in candidates]:
            candidates.append(("mock", ""))

        reply = ""
        for provider, model in candidates:
            try:
                reply = self._run_provider(provider, model, history, user_input)
                self.last_provider_used = provider
                break
            except (httpx.HTTPError, RuntimeError, ValueError):
                continue

        if save_history:
            self.memory.add_message("assistant", reply)
        return reply

    def _run_provider(
        self,
        provider: str,
        model: str,
        history: list[dict[str, str]],
        user_input: str,
    ) -> str:
        if provider == "mock":
            return self._mock_reply(user_input)
        if provider == "ollama":
            return self._ollama_loop(history, user_input, model=model)
        if provider == "openai":
            return self._openai_compat_loop(
                url="https://api.openai.com/v1/chat/completions",
                api_key=self.config.brain.openai_api_key,
                model=model,
                history=history,
                user_input=user_input,
            )
        if provider == "groq":
            return self._openai_compat_loop(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=self.config.brain.groq_api_key,
                model=model,
                history=history,
                user_input=user_input,
            )
        if provider == "gemini":
            return self._gemini_loop(history, user_input, model=model)
        raise ValueError(f"Unknown brain provider '{provider}'.")

    def _mock_reply(self, user_input: str) -> str:
        """Zero-dependency local fallback for testing without an LLM key or Ollama."""
        text = user_input.strip()
        lower = text.lower()
        name = self.config.assistant.name

        if any(k in lower for k in ("what time", "current time", "date today")):
            return f"It is currently {self.tools.execute('get_current_time')}."

        if any(k in lower for k in ("system info", "disk", "os info", "pc status")):
            return self.tools.execute("get_system_info")

        remember_match = re.match(r"remember\s+(?:that\s+)?(.+?)\s+is\s+(.+)", text, re.I)
        if remember_match:
            key, val = remember_match.group(1), remember_match.group(2)
            return self.tools.execute("remember_fact", {"key": key, "value": val})

        if "what do you remember" in lower or "recall" in lower:
            return self.tools.execute("recall_facts")

        if "list pipeline" in lower or "what pipeline" in lower:
            return self.tools.execute("list_pipelines")

        run_match = re.search(r"run\s+(?:the\s+)?([a-zA-Z0-9_-]+)(?:\s+pipeline)?", lower)
        if run_match and self.tools.get("run_pipeline"):
            pipeline_name = run_match.group(1)
            return self.tools.execute("run_pipeline", {"name": pipeline_name})

        if "list schedule" in lower and self.tools.get("list_schedules"):
            return self.tools.execute("list_schedules")

        return (
            f"Hi {self.config.assistant.user_name}, I'm {name} (running in offline mock mode). "
            f"You said: '{text}'. Try asking for the time, system info, 'list pipelines', "
            f"'run morning_briefing', or switch brain.provider in config.yaml to ollama/groq/gemini."
        )

    def _ollama_loop(
        self,
        history: list[dict[str, str]],
        user_input: str,
        model: str | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.build_system_prompt()},
            *history,
            {"role": "user", "content": user_input},
        ]
        url = f"{self.config.brain.ollama_url}/api/chat"
        tools = self.tools.to_openai_tools()

        with httpx.Client(timeout=60.0) as client:
            for _ in range(5):
                resp = client.post(
                    url,
                    json={
                        "model": model or self.config.brain.model,
                        "messages": messages,
                        "tools": tools,
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                msg = resp.json().get("message", {})
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return (msg.get("content") or "").strip()

                messages.append(msg)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    result = self.tools.execute(fn.get("name", ""), fn.get("arguments"))
                    messages.append({"role": "tool", "content": result})

        return "I reached the maximum tool-calling steps while thinking."

    def _openai_compat_loop(
        self,
        url: str,
        api_key: str,
        history: list[dict[str, str]],
        user_input: str,
        model: str | None = None,
    ) -> str:
        if not api_key:
            raise RuntimeError(f"Missing API key for provider '{self.config.brain.provider}'.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.build_system_prompt()},
            *history,
            {"role": "user", "content": user_input},
        ]
        headers = {"Authorization": f"Bearer {api_key}"}
        tools = self.tools.to_openai_tools()

        with httpx.Client(timeout=60.0) as client:
            for _ in range(5):
                resp = client.post(
                    url,
                    headers=headers,
                    json={
                        "model": model or self.config.brain.model,
                        "messages": messages,
                        "tools": tools,
                    },
                )
                resp.raise_for_status()
                choice = resp.json()["choices"][0]["message"]
                tool_calls = choice.get("tool_calls") or []
                if not tool_calls:
                    return (choice.get("content") or "").strip()

                messages.append(choice)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    result = self.tools.execute(fn.get("name", ""), fn.get("arguments"))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", ""),
                            "content": result,
                        }
                    )

        return "I reached the maximum tool-calling steps while thinking."

    def _gemini_loop(
        self,
        history: list[dict[str, str]],
        user_input: str,
        model: str | None = None,
    ) -> str:
        api_key = self.config.brain.gemini_api_key
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY in .env.")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model or self.config.brain.model}:generateContent?key={api_key}"
        )
        contents: list[dict[str, Any]] = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in history
        ]
        contents.append({"role": "user", "parts": [{"text": user_input}]})

        with httpx.Client(timeout=60.0) as client:
            for _ in range(5):
                resp = client.post(
                    url,
                    json={
                        "systemInstruction": {"parts": [{"text": self.build_system_prompt()}]},
                        "contents": contents,
                        "tools": self.tools.to_gemini_tools(),
                    },
                )
                resp.raise_for_status()
                parts = resp.json()["candidates"][0]["content"].get("parts", [])
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not fn_calls:
                    texts = [p.get("text", "") for p in parts if "text" in p]
                    return "\n".join(texts).strip()

                contents.append({"role": "model", "parts": parts})
                fn_responses = []
                for fc in fn_calls:
                    result = self.tools.execute(fc["name"], fc.get("args", {}))
                    fn_responses.append(
                        {
                            "functionResponse": {
                                "name": fc["name"],
                                "response": {"result": result},
                            }
                        }
                    )
                contents.append({"role": "user", "parts": fn_responses})

        return "I reached the maximum tool-calling steps while thinking."

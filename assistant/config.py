"""Configuration loader for the assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class AssistantIdentity:
    name: str = "Nova"
    user_name: str = "User"
    personality: str = "helpful, concise, warm, and proactive"


@dataclass
class BrainConfig:
    provider: str = "mock"
    model: str = "gemini-2.0-flash"
    fallback_provider: str = "ollama"
    fallback_model: str = "qwen2.5:3b"
    ollama_url: str = "http://localhost:11434"
    max_history_messages: int = 20
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""


@dataclass
class VoiceConfig:
    engine: str = "piper"
    name: str = "en_US-lessac-medium"
    speed: float = 1.0


@dataclass
class EarConfig:
    wake_word: str = "hey nova"
    stt_model: str = "tiny"


@dataclass
class AppConfig:
    root_dir: Path
    assistant: AssistantIdentity = field(default_factory=AssistantIdentity)
    brain: BrainConfig = field(default_factory=BrainConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    ear: EarConfig = field(default_factory=EarConfig)
    db_path: Path = field(default_factory=lambda: Path("data/assistant.db"))
    pipelines_dir: Path = field(default_factory=lambda: Path("pipelines"))


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Load configuration from YAML and environment variables."""
    path = Path(config_path).resolve()
    root_dir = path.parent
    load_dotenv(root_dir / ".env")

    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    a_raw = raw.get("assistant", {})
    b_raw = raw.get("brain", {})
    v_raw = raw.get("voice", {})
    e_raw = raw.get("ear", {})
    m_raw = raw.get("memory", {})
    p_raw = raw.get("pipelines", {})

    assistant = AssistantIdentity(
        name=a_raw.get("name", "Nova"),
        user_name=a_raw.get("user_name", "User"),
        personality=a_raw.get("personality", "helpful, concise, warm, and proactive"),
    )
    brain = BrainConfig(
        provider=b_raw.get("provider", "mock").lower(),
        model=b_raw.get("model", "gemini-2.0-flash"),
        fallback_provider=b_raw.get("fallback_provider", "ollama").lower(),
        fallback_model=b_raw.get("fallback_model", "qwen2.5:3b"),
        ollama_url=b_raw.get("ollama_url", "http://localhost:11434").rstrip("/"),
        max_history_messages=int(b_raw.get("max_history_messages", 20)),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
    )
    voice = VoiceConfig(
        engine=v_raw.get("engine", "piper"),
        name=v_raw.get("name", "en_US-lessac-medium"),
        speed=float(v_raw.get("speed", 1.0)),
    )
    ear = EarConfig(
        wake_word=e_raw.get("wake_word", f"hey {assistant.name.lower()}"),
        stt_model=e_raw.get("stt_model", "tiny"),
    )

    db_rel = Path(m_raw.get("db_path", "data/assistant.db"))
    pipelines_rel = Path(p_raw.get("directory", "pipelines"))

    return AppConfig(
        root_dir=root_dir,
        assistant=assistant,
        brain=brain,
        voice=voice,
        ear=ear,
        db_path=db_rel if db_rel.is_absolute() else root_dir / db_rel,
        pipelines_dir=pipelines_rel if pipelines_rel.is_absolute() else root_dir / pipelines_rel,
    )

"""Phase 1 verification tests for config, memory, brain, and pipelines."""

from __future__ import annotations

from pathlib import Path

from assistant.brain import Brain
from assistant.config import load_config
from assistant.memory import MemoryStore
from assistant.pipelines import PipelineEngine, register_pipeline_tools
from assistant.tools import ToolRegistry, register_builtin_tools


def _build_test_app(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "assistant:\n"
        "  name: Atlas\n"
        "  user_name: Tony\n"
        "brain:\n"
        "  provider: mock\n"
        "memory:\n"
        "  db_path: data/test.db\n"
        "pipelines:\n"
        "  directory: pipelines\n",
        encoding="utf-8",
    )
    pipelines_dir = tmp_path / "pipelines"
    pipelines_dir.mkdir()
    (pipelines_dir / "check.yaml").write_text(
        "name: check\n"
        "description: Quick system check\n"
        "steps:\n"
        "  - tool: get_system_info\n",
        encoding="utf-8",
    )
    (pipelines_dir / "brief.yaml").write_text(
        "name: brief\n"
        "description: Briefing\n"
        "steps:\n"
        "  - tool: get_current_time\n"
        "  - prompt: 'Summarize time: {step_1}'\n",
        encoding="utf-8",
    )

    config = load_config(cfg_file)
    memory = MemoryStore(config.db_path)
    tools = ToolRegistry()
    register_builtin_tools(tools, memory)
    brain = Brain(config, memory, tools)
    engine = PipelineEngine(config.pipelines_dir, memory, tools, brain.think)
    register_pipeline_tools(tools, engine)
    return config, memory, tools, brain, engine


def test_config_and_memory(tmp_path: Path) -> None:
    config, memory, _, brain, _ = _build_test_app(tmp_path)
    assert config.assistant.name == "Atlas"
    assert config.ear.wake_word == "hey atlas"

    reply = brain.think("remember my favorite tea is green tea")
    assert "green tea" in reply
    assert memory.get_fact("my favorite tea") == "green tea"
    assert len(memory.get_recent_messages()) == 2


def test_pipeline_execution_and_scheduling(tmp_path: Path) -> None:
    _, memory, _, brain, engine = _build_test_app(tmp_path)
    engine.start_scheduler()
    try:
        listed = brain.think("list pipelines")
        assert "check" in listed and "brief" in listed

        out = brain.think("run check pipeline")
        assert "OS:" in out

        brief_out = engine.run("brief")
        assert "Atlas" in brief_out

        sched_msg = engine.schedule("check", "interval", "10m", schedule_id="test_sched")
        assert "test_sched" in sched_msg
        assert len(memory.list_schedules()) == 1

        rem_msg = engine.remove_schedule("test_sched")
        assert "Removed" in rem_msg
        assert len(memory.list_schedules()) == 0
    finally:
        engine.stop_scheduler()


def test_brain_online_to_offline_fallback(tmp_path: Path, monkeypatch) -> None:
    config, _, _, brain, _ = _build_test_app(tmp_path)
    config.brain.provider = "openai"
    config.brain.model = "gpt-4o-mini"
    config.brain.openai_api_key = ""
    config.brain.fallback_provider = "ollama"
    config.brain.fallback_model = "qwen2.5:3b"

    # Simulate Ollama working offline when Gemini is unavailable
    monkeypatch.setattr(brain, "_ollama_loop", lambda h, u, model=None: f"ollama({model}): ok")
    reply = brain.think("hello")
    assert reply == "ollama(qwen2.5:3b): ok"
    assert brain.last_provider_used == "ollama"

    # Simulate Ollama also unreachable -> falls back to built-in mock safely
    def _fail_ollama(*args, **kwargs):
        raise RuntimeError("Ollama offline")

    monkeypatch.setattr(brain, "_ollama_loop", _fail_ollama)
    fallback_reply = brain.think("what time is it")
    assert brain.last_provider_used == "mock"
    assert "It is currently" in fallback_reply

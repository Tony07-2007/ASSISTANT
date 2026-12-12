"""Phase 1 CLI entry point for chatting with your assistant and running pipelines."""

from __future__ import annotations

from assistant.brain import Brain
from assistant.config import load_config
from assistant.memory import MemoryStore
from assistant.pipelines import PipelineEngine, register_pipeline_tools
from assistant.tools import ToolRegistry, register_builtin_tools


def main() -> None:
    config = load_config("config.yaml")
    memory = MemoryStore(config.db_path)
    tools = ToolRegistry()
    register_builtin_tools(tools, memory)

    brain = Brain(config, memory, tools)

    def on_scheduled_output(pipeline_name: str, output: str) -> None:
        print(f"\n[AUTO-PIPELINE: {pipeline_name}]\n{output}\nYou: ", end="", flush=True)

    engine = PipelineEngine(
        pipelines_dir=config.pipelines_dir,
        memory=memory,
        tools=tools,
        think_fn=brain.think,
        on_scheduled_output=on_scheduled_output,
    )
    register_pipeline_tools(tools, engine)
    engine.start_scheduler()

    name = config.assistant.name
    print(f"{name} is online (provider: {config.brain.provider}). Type 'exit' to quit.")
    print("Tip: try 'what time is it', 'remember my favorite color is blue', 'list pipelines', or 'run morning_briefing'.\n")

    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            reply = brain.think(user_input)
            print(f"{name}: {reply}\n")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        engine.stop_scheduler()
        print(f"\n{name}: Goodbye!")


if __name__ == "__main__":
    main()

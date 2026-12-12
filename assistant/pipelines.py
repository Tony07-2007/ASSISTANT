"""Custom multi-step Pipeline Engine and APScheduler background runner."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from assistant.memory import MemoryStore
from assistant.tools import Tool, ToolRegistry


@dataclass
class PipelineStep:
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    prompt: str | None = None


@dataclass
class PipelineDef:
    name: str
    description: str
    steps: list[PipelineStep]
    default_schedule: dict[str, str] | None = None


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _render_template(value: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format_map(_SafeDict(ctx))
    if isinstance(value, dict):
        return {k: _render_template(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [_render_template(v, ctx) for v in value]
    return value


def _parse_interval(spec: str) -> dict[str, int]:
    match = re.fullmatch(r"\s*(\d+)\s*([smhd])\s*", spec.lower())
    if not match:
        raise ValueError(f"Invalid interval '{spec}'. Use e.g. '30s', '15m', '2h', or '1d'.")
    amount = int(match.group(1))
    unit = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[match.group(2)]
    return {unit: amount}


class PipelineEngine:
    """Loads YAML pipelines, runs them step-by-step, and schedules automatic runs."""

    def __init__(
        self,
        pipelines_dir: Path,
        memory: MemoryStore,
        tools: ToolRegistry,
        think_fn: Callable[[str, bool], str],
        on_scheduled_output: Callable[[str, str], None] | None = None,
    ) -> None:
        self.pipelines_dir = Path(pipelines_dir)
        self.pipelines_dir.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.tools = tools
        self.think_fn = think_fn
        self.on_scheduled_output = on_scheduled_output
        self.pipelines: dict[str, PipelineDef] = {}
        self.scheduler = BackgroundScheduler()
        self.reload()

    def reload(self) -> None:
        self.pipelines.clear()
        for path in sorted(self.pipelines_dir.glob("*.y*ml")):
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            name = data.get("name") or path.stem
            steps = [
                PipelineStep(
                    tool=s.get("tool"),
                    args=s.get("args") or {},
                    prompt=s.get("prompt"),
                )
                for s in data.get("steps", [])
            ]
            self.pipelines[name] = PipelineDef(
                name=name,
                description=data.get("description", ""),
                steps=steps,
                default_schedule=data.get("schedule"),
            )

    def list_pipelines(self) -> list[dict[str, str]]:
        return [
            {"name": p.name, "description": p.description}
            for p in self.pipelines.values()
        ]

    def run(self, name: str, params: dict[str, Any] | None = None) -> str:
        pipeline = self.pipelines.get(name)
        if not pipeline:
            available = ", ".join(self.pipelines.keys()) or "none"
            return f"Pipeline '{name}' not found. Available: {available}."

        ctx: dict[str, Any] = dict(params or {})
        ctx["prev_output"] = ""
        outputs: list[str] = []

        for idx, step in enumerate(pipeline.steps, start=1):
            if step.tool:
                rendered_args = _render_template(step.args, ctx)
                result = self.tools.execute(step.tool, rendered_args)
            elif step.prompt:
                rendered_prompt = _render_template(step.prompt, ctx)
                result = self.think_fn(rendered_prompt, False)
            else:
                result = f"Step {idx} skipped (no tool or prompt)."

            ctx["prev_output"] = result
            ctx[f"step_{idx}"] = result
            outputs.append(result)

        return outputs[-1] if outputs else f"Pipeline '{name}' completed (0 steps)."

    def _run_scheduled(self, pipeline_name: str, params: dict[str, Any]) -> None:
        result = self.run(pipeline_name, params)
        if self.on_scheduled_output:
            self.on_scheduled_output(pipeline_name, result)

    def _build_trigger(self, trigger_type: str, trigger_spec: str):
        t = trigger_type.lower().strip()
        if t == "interval":
            return IntervalTrigger(**_parse_interval(trigger_spec))
        if t == "cron":
            return CronTrigger.from_crontab(trigger_spec)
        raise ValueError(f"Unsupported trigger_type '{trigger_type}'. Use 'interval' or 'cron'.")

    def schedule(
        self,
        pipeline_name: str,
        trigger_type: str,
        trigger_spec: str,
        params: dict[str, Any] | None = None,
        schedule_id: str | None = None,
        persist: bool = True,
    ) -> str:
        if pipeline_name not in self.pipelines:
            return f"Cannot schedule unknown pipeline '{pipeline_name}'."

        sid = schedule_id or f"{pipeline_name}_{uuid.uuid4().hex[:6]}"
        trigger = self._build_trigger(trigger_type, trigger_spec)
        self.scheduler.add_job(
            self._run_scheduled,
            trigger=trigger,
            args=[pipeline_name, params or {}],
            id=sid,
            replace_existing=True,
        )
        if persist:
            self.memory.save_schedule(sid, pipeline_name, trigger_type, trigger_spec, params)
        return f"Scheduled '{pipeline_name}' ({trigger_type}: {trigger_spec}) with id '{sid}'."

    def remove_schedule(self, schedule_id: str) -> str:
        if self.scheduler.get_job(schedule_id):
            self.scheduler.remove_job(schedule_id)
        removed = self.memory.delete_schedule(schedule_id)
        if removed:
            return f"Removed schedule '{schedule_id}'."
        return f"Schedule '{schedule_id}' not found."

    def start_scheduler(self) -> None:
        if not self.scheduler.running:
            self.scheduler.start()

        for p in self.pipelines.values():
            if p.default_schedule:
                self.schedule(
                    pipeline_name=p.name,
                    trigger_type=p.default_schedule["type"],
                    trigger_spec=p.default_schedule["spec"],
                    schedule_id=f"yaml_{p.name}",
                    persist=False,
                )

        for row in self.memory.list_schedules():
            try:
                self.schedule(
                    pipeline_name=row["pipeline_name"],
                    trigger_type=row["trigger_type"],
                    trigger_spec=row["trigger_spec"],
                    params=row["params"],
                    schedule_id=row["id"],
                    persist=False,
                )
            except Exception:
                pass

    def stop_scheduler(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)


def register_pipeline_tools(registry: ToolRegistry, engine: PipelineEngine) -> None:
    """Expose pipeline listing, execution, and scheduling to the Brain."""

    def list_pipelines() -> str:
        items = engine.list_pipelines()
        if not items:
            return "No pipelines defined yet."
        return "\n".join(f"- {p['name']}: {p['description']}" for p in items)

    def run_pipeline(name: str, params: dict[str, Any] | None = None) -> str:
        return engine.run(name, params)

    def schedule_pipeline(
        name: str,
        trigger_type: str,
        trigger_spec: str,
    ) -> str:
        return engine.schedule(name, trigger_type, trigger_spec)

    def list_schedules() -> str:
        rows = engine.memory.list_schedules()
        if not rows:
            return "No saved schedules."
        return "\n".join(
            f"- {r['id']}: {r['pipeline_name']} ({r['trigger_type']}={r['trigger_spec']})"
            for r in rows
        )

    def remove_schedule(schedule_id: str) -> str:
        return engine.remove_schedule(schedule_id)

    registry.register(
        Tool(
            name="list_pipelines",
            description="List all available automation pipelines.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=list_pipelines,
        )
    )
    registry.register(
        Tool(
            name="run_pipeline",
            description="Execute a named automation pipeline immediately.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Name of the pipeline to run"},
                    "params": {"type": "object", "description": "Optional parameters for the pipeline"},
                },
                "required": ["name"],
            },
            handler=run_pipeline,
        )
    )
    registry.register(
        Tool(
            name="schedule_pipeline",
            description="Schedule a pipeline to run automatically using 'interval' (e.g. '30m') or 'cron' (e.g. '0 8 * * *').",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Pipeline name"},
                    "trigger_type": {"type": "string", "enum": ["interval", "cron"]},
                    "trigger_spec": {"type": "string", "description": "Interval like '15m' or 5-field cron like '0 8 * * *'"},
                },
                "required": ["name", "trigger_type", "trigger_spec"],
            },
            handler=schedule_pipeline,
        )
    )
    registry.register(
        Tool(
            name="list_schedules",
            description="List all saved automatic pipeline schedules.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=list_schedules,
        )
    )
    registry.register(
        Tool(
            name="remove_schedule",
            description="Delete a scheduled pipeline by its schedule ID.",
            parameters={
                "type": "object",
                "properties": {
                    "schedule_id": {"type": "string", "description": "ID of the schedule to remove"},
                },
                "required": ["schedule_id"],
            },
            handler=remove_schedule,
        )
    )

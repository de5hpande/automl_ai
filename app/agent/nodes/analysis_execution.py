"""Read-only analysis nodes with real LangGraph custom activity events."""
import argparse
import json
import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langgraph.types import Command
from pydantic import ValidationError

from app.agent.execution_planner import (
    AnalysisExecutor, AnalysisIntent, ExecutionPlanner, PlanningError,
    parse_fields, validate_intent,
)
from app.agent.state import AgentState, initial_state
from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.providers.execution.sandbox_executor import LocalMontyProvider
from app.providers.llm.provider import create_chat_model
from app.schemas.execution_schemas import Strategy
from app.security.metadata_sanitizer import MetadataPolicy
from app.storage.dataset_repository import DatasetRepository, LocalDatasetRepository
from app.streaming.activity_events import activity

logger = logging.getLogger("megagon.agent.analysis")


class IntentPlanner(Protocol):
    def plan(self, question: str, aliases: list[str]) -> AnalysisIntent: ...


@dataclass(frozen=True)
class AnalysisOptions:
    planner: IntentPlanner
    executor: AnalysisExecutor
    field_items: tuple[str, ...]
    allowed_strategies: frozenset[Strategy]


class AnalysisNodes:
    def __init__(self, repository: DatasetRepository, sheet: str | None, options: AnalysisOptions):
        self.repository = repository
        self.sheet = sheet
        self.options = options

    def _read(self, state: AgentState):
        ref = state["dataset"]
        path = self.repository.resolve(ref["dataset_id"], ref["version"])
        data = DatasetReader().read(path, self.sheet)
        fields = parse_fields(list(self.options.field_items), data)
        return data, fields

    @staticmethod
    def _step(state: AgentState):
        return partial(activity, get_stream_writer(), state["project_id"], state["run_id"])

    def plan_analysis(self, state: AgentState) -> dict:
        step = self._step(state)
        with step("prepare_analysis_fields"):
            _, fields = self._read(state)
        with step("plan_analysis"):
            # Only the submitted question and explicitly approved aliases go to the planner.
            intent = self.options.planner.plan(state["goal"], list(fields))
        with step("validate_analysis_intent"):
            validate_intent(intent, fields)
        return {"analysis_intent": intent.model_dump(mode="json"), "current_step": "analysis_planned"}

    def execute_analysis(self, state: AgentState) -> dict:
        step = self._step(state)
        with step("load_analysis_dataset"):
            data, fields = self._read(state)
        with step("execute_analysis"):
            intent = AnalysisIntent.model_validate(state["analysis_intent"])
            result = self.options.executor.execute(
                intent, data, fields, self.options.allowed_strategies, activity_scope=step,
            )
        with step("validate_analysis_result"):
            try:
                # Do not publish invalid/non-JSON results to the UI or checkpoint.
                json.dumps(result, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise PlanningError("Analysis result is not valid JSON.") from exc
        return {
            "analysis_result": result,
            "current_step": "analysis_completed",
            # Keep group values and result rows out of chat history/LLM prompts.
            "messages": [AIMessage(content=f"Analysis completed using {result['strategy']}.")],
        }


def run_analysis(repository: DatasetRepository, dataset_id: str, version: int,
                 question: str, options: AnalysisOptions, sheet: str | None = None) -> dict:
    from app.agent.graph import build_graph

    graph = build_graph(None, MetadataPolicy(), repository=repository, sheet=sheet, analysis=options)
    run_id = uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    state = initial_state("local", run_id, {"dataset_id": dataset_id, "version": version})
    for event in graph.stream(state, config, stream_mode="custom", durability="sync"):
        print(json.dumps(event), flush=True)
    snapshot = graph.get_state(config)
    if snapshot.next != ("collect_goal",) or not snapshot.interrupts:
        raise PlanningError("Expected a pending analysis question.")
    # The CLI supplies the user's reply to the same human-in-the-loop interrupt.
    for event in graph.stream(Command(resume=question), config, stream_mode="custom", durability="sync"):
        print(json.dumps(event), flush=True)
    result = graph.get_state(config).values
    if result.get("current_step") != "analysis_completed":
        raise PlanningError("Analysis did not complete.")
    return result["analysis_result"]


# Offline only: fixed structured intents stand in for the LLM, not the real executors.
@dataclass(frozen=True)
class DemoPlanner:
    intent: AnalysisIntent

    def plan(self, question: str, aliases: list[str]) -> AnalysisIntent:
        return self.intent


def run_demo(mode: str) -> dict:
    demos = {
        "tool": ("Summarize the dataset", AnalysisIntent(operation="dataset_summary", column=None, aggregate=None, group_by=None)),
        "sql": ("Average value", AnalysisIntent(operation="aggregate", column="value", aggregate="avg", group_by=None)),
        "sandbox": ("Count peaks in row order", AnalysisIntent(operation="count_peaks", column="value", aggregate=None, group_by=None)),
    }
    question, intent = demos[mode]
    with TemporaryDirectory() as directory:
        source = Path(directory) / "signals.csv"
        source.write_text("signal\n2\n9\n3\n8\n4\n7\n1\n", encoding="utf-8")
        repository = LocalDatasetRepository(Path(directory) / "datasets")
        key, version = repository.save(source)
        options = AnalysisOptions(DemoPlanner(intent), AnalysisExecutor(LocalMontyProvider()),
                                  ("value=signal",), frozenset(Strategy))
        return run_analysis(repository, key, version, question, options)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the read-only LangGraph analysis branch.")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--sheet")
    parser.add_argument("--question", help="This question and approved aliases are sent to the configured LLM.")
    parser.add_argument("--field", action="append", default=[], metavar="ALIAS=COLUMN")
    parser.add_argument("--allow-local-sandbox", action="store_true")
    parser.add_argument("--demo", choices=["tool", "sql", "sandbox"])
    args = parser.parse_args()
    configure_logging()
    try:
        if args.file is None:
            if args.question is not None or args.field or args.sheet is not None or args.allow_local_sandbox:
                parser.error("Use a dataset file for live analysis or --demo for a synthetic test.")
            result = run_demo(args.demo or "sql")
        else:
            if args.demo or not args.question or not args.question.strip():
                parser.error("Provide a non-empty --question with a dataset; --demo uses synthetic data.")
            repo = LocalDatasetRepository()
            key, version = repo.save(args.file)
            allowed = {Strategy.TOOL, Strategy.SQL}
            if args.allow_local_sandbox:
                allowed.add(Strategy.SANDBOX)
            options = AnalysisOptions(ExecutionPlanner(create_chat_model()), AnalysisExecutor(LocalMontyProvider()),
                                      tuple(args.field), frozenset(allowed))
            result = run_analysis(repo, key, version, args.question, options, args.sheet)
        # This final result is for the local CLI operator, not an activity event.
        print(json.dumps(result, indent=2, allow_nan=False))
    except (MegagonError, OSError, ValidationError) as exc:
        logger.exception("Analysis failed: %s", exc, extra={"error_code": getattr(exc, "code", "analysis_error")})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

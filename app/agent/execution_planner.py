"""Translate a user request to a supported intent and run it locally."""
import argparse
import json
import logging
import math
import re
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.providers.execution.router import PRIORITY
from app.providers.execution.sandbox_executor import LocalMontyProvider, PeakSummary
from app.providers.execution.sql_executor import QueryPlan, execute_sql
from app.providers.execution.tool_executor import execute_tool
from app.providers.llm.provider import create_chat_model
from app.schemas.execution_schemas import Contract, Strategy

logger = logging.getLogger("megagon.agent.execution_planner")
Operation = Literal["dataset_summary", "duplicate_summary", "aggregate", "count_peaks", "unsupported"]


class PlanningError(MegagonError):
    code = "planning_error"


# All parameters are explicit. The LLM returns no executable code or SQL.
class AnalysisIntent(Contract):
    operation: Operation
    column: str | None
    aggregate: Literal["count", "avg", "sum", "min", "max"] | None
    group_by: str | None


class ExecutionPlanner:
    def __init__(self, model: BaseChatModel):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Classify the requested read-only analysis. Use only listed aliases. "
             "dataset_summary: unfiltered row count and missing-cell count; all other fields null. "
             "duplicate_summary: count duplicate rows (or duplicates in column); aggregate and group_by null. "
             "aggregate: one unfiltered count, avg, sum, min or max, optionally grouped by an alias; "
             "column null for count (row count), otherwise numeric column. "
             "count_peaks: count strict local maxima of one numeric column in row order; only column set. "
             "Unsupported: any other task, filters, date windows, mutations, or multiple unrelated operations. "
             "Do not approximate unsupported requests; return unsupported and null arguments."),
            ("human", "Approved aliases: {aliases}\nRequest: {question}"),
        ])
        self.chain = prompt | model.with_structured_output(AnalysisIntent)

    def plan(self, question: str, aliases: list[str]) -> AnalysisIntent:
        try:
            intent = self.chain.invoke({"question": question, "aliases": sorted(aliases)})
        except Exception as exc:
            raise PlanningError("Model planning failed. Check provider configuration.") from exc
        if not isinstance(intent, AnalysisIntent):
            raise PlanningError("Model did not return a valid intent.")
        return intent


def validate_intent(intent: AnalysisIntent, fields: dict[str, str]) -> None:
    if intent.operation == "unsupported":
        raise PlanningError("No supported implementation for this request.")
    for alias in (intent.column, intent.group_by):
        if alias is not None and alias not in fields:
            raise PlanningError("The intent references an unapproved field alias.")

    if intent.operation == "aggregate":
        if intent.aggregate is None or (intent.aggregate == "count") != (intent.column is None):
            raise PlanningError("Invalid aggregate or measure.")
    elif intent.aggregate is not None or intent.group_by is not None:
        raise PlanningError("Unexpected parameters for the selected operation.")
    elif intent.operation == "dataset_summary" and intent.column is not None:
        raise PlanningError("Dataset summary takes no column argument.")
    elif intent.operation == "count_peaks" and intent.column is None:
        raise PlanningError("Peak counting requires one numeric column.")


class PeakProvider(Protocol):
    def run_peaks(self, values: list[float]) -> str: ...


Handler = Callable[[AnalysisIntent, pd.DataFrame, dict[str, str]], dict]


class AnalysisExecutor:
    def __init__(self, sandbox: PeakProvider):
        self.sandbox = sandbox
        # Capability registry: extend with additional supported operations later.
        self.registry: dict[Strategy, dict[str, Handler]] = {
            Strategy.TOOL: {"dataset_summary": self._tool, "duplicate_summary": self._tool},
            Strategy.SQL: {"aggregate": self._sql},
            Strategy.SANDBOX: {"count_peaks": self._sandbox},
        }

    @staticmethod
    def _tool(intent: AnalysisIntent, data: pd.DataFrame, fields: dict[str, str]) -> dict:
        args = {} if intent.column is None else {"column": fields[intent.column]}
        return execute_tool(intent.operation, data, args)

    @staticmethod
    def _sql(intent: AnalysisIntent, data: pd.DataFrame, fields: dict[str, str]) -> dict:
        query = QueryPlan(aggregate=intent.aggregate, measure=intent.column, group_by=intent.group_by)
        return execute_sql(data, fields, query)

    def _sandbox(self, intent: AnalysisIntent, data: pd.DataFrame, fields: dict[str, str]) -> dict:
        if len(data) > 10_000:
            raise PlanningError("Peak analysis is limited to 10,000 rows.")
        try:
            values = pd.to_numeric(data[fields[intent.column]], errors="raise").astype(float).tolist()
            if any(not math.isfinite(value) for value in values):
                raise PlanningError("Peak analysis requires finite numeric values.")
            raw = self.sandbox.run_peaks(values)
            summary = PeakSummary.model_validate_json(raw)
            if summary.peaks > max(0, (len(values) - 1) // 2):
                raise PlanningError("Peak count exceeds the possible maximum.")
            return summary.model_dump()
        except MegagonError:
            raise
        except Exception as exc:
            raise PlanningError("Peak analysis failed or produced an invalid result.") from exc

    def execute(self, intent: AnalysisIntent, data: pd.DataFrame, fields: dict[str, str],
                allowed: frozenset[Strategy], *,
                activity_scope: Callable[[str], AbstractContextManager[None]] | None = None) -> dict:
        step = activity_scope or (lambda _: nullcontext())
        if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", alias) or column not in data.columns
               for alias, column in fields.items()):
            raise PlanningError("Invalid local alias mapping.")
        validate_intent(intent, fields)
        for strategy in PRIORITY:
            with step(f"check_{strategy.value}"):
                handler = self.registry.get(strategy, {}).get(intent.operation)
                if handler is None:
                    logger.info("Strategy does not support this intent: %s", strategy.value)
                    continue  # Only lack of capability permits checking the next strategy.
                if strategy not in allowed:
                    raise PlanningError(f"Execution blocked for {strategy.value}.")
                logger.info("Selected strategy: %s", strategy.value)
            # Failures propagate; never fall back on failure or policy denial.
            with step(f"execute_{strategy.value}"):
                result = handler(intent, data, fields)
            return {"operation": intent.operation, "strategy": strategy.value, "result": result}
        raise PlanningError("No registered execution capability for this intent.")


def parse_fields(items: list[str], data: pd.DataFrame) -> dict[str, str]:
    fields = {}
    for item in items:
        alias, sep, column = item.partition("=")
        if not sep or alias in fields or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", alias) or column not in data:
            raise PlanningError("Use unique --field alias=column mappings to existing columns.")
        fields[alias] = column
    return fields


def run_demo(executor: AnalysisExecutor) -> None:
    data = pd.DataFrame({"signal": ["2", "9", "3", "8", "4", "7", "1"]})
    fields = {"value": "signal"}
    allowed = frozenset(Strategy)  # Synthetic local demo; no remote provider.
    intents = [
        AnalysisIntent(operation="dataset_summary", column=None, aggregate=None, group_by=None),
        AnalysisIntent(operation="aggregate", column="value", aggregate="avg", group_by=None),
        AnalysisIntent(operation="count_peaks", column="value", aggregate=None, group_by=None),
    ]
    for intent in intents:
        print(json.dumps(executor.execute(intent, data, fields, allowed), indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan and execute a supported local analysis.")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--sheet")
    parser.add_argument("--field", action="append", default=[], metavar="ALIAS=COLUMN")
    parser.add_argument("--question", help="Send this question and approved aliases to the configured LLM")
    parser.add_argument("--allow-local-sandbox", action="store_true")
    args = parser.parse_args()
    configure_logging()
    executor = AnalysisExecutor(LocalMontyProvider())
    try:
        if args.file is None and args.question is None and not args.field and args.sheet is None:
            run_demo(executor)
            return
        if args.file is None or not args.question:
            parser.error("Provide a dataset and --question, or run with no arguments for the offline demo.")
        data = DatasetReader().read(args.file, args.sheet)
        fields = parse_fields(args.field, data)
        intent = ExecutionPlanner(create_chat_model()).plan(args.question, list(fields))
        allowed = {Strategy.TOOL, Strategy.SQL}
        if args.allow_local_sandbox:
            allowed.add(Strategy.SANDBOX)
        print(json.dumps(executor.execute(intent, data, fields, frozenset(allowed)),
                         indent=2, allow_nan=False))
    except (MegagonError, OSError, ValidationError) as exc:
        logger.error("Analysis rejected: %s", type(exc).__name__,
                     extra={"error_code": getattr(exc, "code", "analysis_error")})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

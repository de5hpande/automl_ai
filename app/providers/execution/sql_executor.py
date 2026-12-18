"""Local analytical SQL over explicitly mapped fields."""
import argparse
import json
import re
import math
from pathlib import Path
from datetime import date, timedelta
from threading import Timer
from typing import Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    aggregate: Literal["count", "avg", "sum", "min", "max"]
    measure: str | None
    group_by: str | None


def generate_plan(question, aliases, model, window_days=None):
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Plan one grouped or global aggregate. Use only listed aliases. "
         "count means row count with null measure. Other aggregates need a numeric "
         "measure. Use null group_by for totals. Local lookback days: {days} (None means all rows). "
         "Reject any other filters or mismatched periods. If unsupported use measure='!unsupported'. {feedback}"),
        ("human", "Available fields: {fields}\nRequest: {question}"),
    ])
    chain = prompt | model.with_structured_output(QueryPlan)
    feedback = ""
    for _ in range(2):
        try:
            plan = chain.invoke({"days": window_days, "fields": sorted(aliases), "question": question,
                                 "feedback": feedback})
        except Exception as exc:
            raise MegagonError("Model request failed. Check provider settings.") from exc
        if isinstance(plan, QueryPlan):
            if plan.measure == "!unsupported":
                raise MegagonError("This request exceeds the supported SQL operations.")
            try:
                validate_plan(plan, aliases)
                return plan
            except MegagonError as exc:
                feedback = str(exc)
    raise MegagonError("The model did not produce a supported query plan.")


def validate_plan(plan, aliases):
    if (plan.aggregate == "count") != (plan.measure is None):
        raise MegagonError("Use a null measure only for row counts.")
    for field in (plan.measure, plan.group_by):
        if field is not None and field not in aliases:
            raise MegagonError("Choose only the listed aliases.")


def execute_sql(data: pd.DataFrame, fields: dict[str, str], plan: QueryPlan,
                window: tuple[str, date, int] | None = None) -> dict:
    validate_plan(plan, fields)
    selected = {}
    if plan.group_by is not None:
        selected["group_key"] = data[fields[plan.group_by]]
    if plan.measure is not None:
        selected["metric"] = data[fields[plan.measure]]
    if not selected:
        selected["row_id"] = data.index

    params = []
    where = ""
    if window:
        column, cutoff, days = window
        if column not in data.columns or not 1 <= days <= 36500 or days >= cutoff.toordinal():
            raise MegagonError("Invalid date column or lookback window.")
        selected["event_date"] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="coerce")
        if selected["event_date"].isna().any():
            raise MegagonError("Use valid YYYY-MM-DD dates for every event.")
        params = [cutoff - timedelta(days=days), cutoff]
        where = " WHERE event_date >= ? AND event_date < ?"

    aggregates = {"avg": "AVG", "sum": "SUM", "min": "MIN", "max": "MAX"}
    expr = "COUNT(*)"
    if plan.measure is not None:
        expr = f"{aggregates[plan.aggregate]}(CAST(NULLIF(TRIM(metric), '') AS DOUBLE))"
    group = "group_key, " if plan.group_by is not None else ""
    order = " GROUP BY group_key ORDER BY group_key" if group else ""
    sql = f"SELECT {group}{expr} AS value FROM input_data{where}{order} LIMIT 101"
    config = {"enable_external_access": False, "threads": 1, "memory_limit": "256MB"}
    with duckdb.connect(":memory:", config=config) as db:
        db.register("input_data", pd.DataFrame(selected))
        timer = Timer(10, db.interrupt)
        timer.start()
        try:
            rows = db.execute(sql, params).fetchall()
        except duckdb.Error as exc:
            raise MegagonError("Query failed. Check numeric values and resource limits.") from exc
        finally:
            timer.cancel()
            timer.join()
    if any(isinstance(row[-1], float) and not math.isfinite(row[-1]) for row in rows):
        raise MegagonError("Non-finite aggregate value.")
    result = [{"group": row[0], "value": row[1]} if group else {"value": row[0]}
              for row in rows[:100]]
    return {"strategy": "sql", "plan": plan.model_dump(), "sql": sql,
            "parameters": [p.isoformat() for p in params],
            "result": result, "truncated": len(rows) > 100}


def add_query_options(parser):
    parser.add_argument("--field", action="append", default=[], metavar="ALIAS=COLUMN")
    parser.add_argument("--date-column")
    parser.add_argument("--cutoff", type=date.fromisoformat)
    parser.add_argument("--days", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--question", help="Send this question and aliases to the configured model")
    mode.add_argument("--aggregate", choices=["avg", "sum", "min", "max", "count"])
    parser.add_argument("--measure")
    parser.add_argument("--group-by")


def run_query(data, args):
    fields = {}
    for item in args.field:
        alias, _, column = item.partition("=")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", alias) or alias in fields or column not in data:
            raise MegagonError("Provide unique lowercase aliases mapped to existing columns.")
        fields[alias] = column
    window = (args.date_column, args.cutoff, args.days)
    if all(item is None for item in window):
        window = None
    elif None in window:
        raise MegagonError("Use --date-column, --cutoff and --days together.")
    if args.question:
        if args.measure or args.group_by or not fields:
            raise MegagonError("Use --field mappings with --question.")
        from app.providers.llm.provider import create_chat_model
        try:
            model = create_chat_model()
        except Exception as exc:
            raise MegagonError("Check model configuration and credentials.") from exc
        plan = generate_plan(args.question, fields, model, args.days)
    elif args.aggregate:
        plan = QueryPlan(aggregate=args.aggregate, measure=args.measure, group_by=args.group_by)
    else:
        raise MegagonError("Choose --question or --aggregate.")
    return execute_sql(data, fields, plan, window)


def main():
    parser = argparse.ArgumentParser(description="Execute a constrained analytical query.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--sheet")
    add_query_options(parser)
    args = parser.parse_args()
    configure_logging()
    try:
        data = DatasetReader().read(args.file, args.sheet)
        print(json.dumps(run_query(data, args), indent=2, allow_nan=False))
    except (OSError, MegagonError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

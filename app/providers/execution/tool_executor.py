import argparse
import json
import logging
from functools import partial
from pathlib import Path

import pandas as pd
from langchain_core.tools import BaseTool, tool
from pydantic import Field, ValidationError

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.profiling.dataset_profiler import profile_dataset
from app.schemas.execution_schemas import Contract, Count, DatasetSummary


logger = logging.getLogger("megagon.execution.tools")


class NoArguments(Contract):
    pass


class DuplicateArgs(Contract):
    column: str | None = Field(default=None, min_length=1, strict=True)


class DuplicateSummary(Contract):
    duplicate_rows: Count


def build_tools(data: pd.DataFrame) -> dict[str, BaseTool]:
    @tool(args_schema=NoArguments)
    def dataset_summary() -> dict[str, int]:
        """Count rows and missing cells in the current dataset."""
        profile = profile_dataset(data)
        if profile.validation.status == "failed":
            raise MegagonError("No usable values.")
        return DatasetSummary(
            rows=profile.validation.rows, missing_cells=profile.missing_cells
        ).model_dump()

    @tool(args_schema=DuplicateArgs)
    def duplicate_summary(column: str | None = None) -> dict[str, int]:
        """Count repeats after the first occurrence across full rows or one column."""
        if column is not None and column not in data.columns:
            raise MegagonError("Unknown column.")
        count = data.duplicated(subset=column, keep="first").sum()
        return DuplicateSummary(duplicate_rows=int(count)).model_dump()

    tools = (dataset_summary, duplicate_summary)
    return {item.name: item for item in tools}


def execute_tool(
    name: str, data: pd.DataFrame, arguments: dict | None = None
) -> dict[str, int]:
    selected = build_tools(data).get(name)
    if selected is None:
        raise MegagonError("Unknown Python tool.")
    try:
        raw = {} if arguments is None else arguments
        validated = selected.get_input_schema().model_validate(raw)
        return selected.invoke(validated.model_dump(exclude_unset=True))
    except ValidationError as exc:
        raise MegagonError("Invalid tool arguments or result.") from exc


def tool_handlers():
    tools = build_tools(pd.DataFrame())
    return {
        name: partial(execute_tool, name)
        for name in tools
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and run local Python tools.")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--sheet")
    parser.add_argument("--operation", default="dataset_summary")
    parser.add_argument("--column")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    configure_logging()

    if args.list:
        for item in build_tools(pd.DataFrame()).values():
            print(item.name, "-", item.description)
        return
    if not args.file:
        parser.error("Provide a dataset file or use --list.")
    try:
        data = DatasetReader().read(args.file, args.sheet)
        arguments = {} if args.column is None else {"column": args.column}
        result = execute_tool(args.operation, data, arguments)
    except MegagonError as exc:
        logger.warning("Tool rejected", extra={"error_code": exc.code})
        parser.exit(1, f"{exc}\n")
    except OSError:
        parser.exit(2, "Check the file path and permissions.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

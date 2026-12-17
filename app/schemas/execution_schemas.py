from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Strategy(str, Enum):

    TOOL = "registered_tool"
    SQL = "sql"
    SANDBOX = "sandbox"


class Contract(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )


class ExecutionRequest(Contract):

    operation: str = Field(
        pattern=r"^[a-z][a-z0-9_]{0,63}$"
    )


Count = Annotated[
    int,
    Field(strict=True, ge=0)
]


class DatasetSummary(Contract):

    rows: Count
    missing_cells: Count


class CitySummary(Contract):

    cities: Count
    largest_group_rows: Count


class ExecutionResult(Contract):

    strategy: Strategy
    result: dict[str, Count]


if __name__ == "__main__":

    request = ExecutionRequest(
        operation="dataset_summary"
    )

    summary = DatasetSummary(
        rows=4,
        missing_cells=1
    )

    response = ExecutionResult(
        strategy=Strategy.TOOL,
        result=summary.model_dump()
    )

    print(request.model_dump_json(indent=2))

    print(response.model_dump_json(indent=2))
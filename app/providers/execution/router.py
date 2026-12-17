import argparse
import json
import logging

from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import ValidationError

from app.schemas.execution_schemas import (
    CitySummary,
    DatasetSummary,
    ExecutionRequest,
    ExecutionResult,
    Strategy,
)

import duckdb
import pandas as pd

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging

from app.ml_engine.ingestion.dataset_reader import (
    DatasetReader,
)

from app.ml_engine.profiling.dataset_profiler import (
    profile_dataset,
)


logger = logging.getLogger("megagon.execution")

RESULT_SCHEMAS = {
    "dataset_summary": DatasetSummary,
    "city_summary": CitySummary,
}

Handler = Callable[
    [pd.DataFrame],
    dict[str, int]
]


PRIORITY = (
    Strategy.TOOL,
    Strategy.SQL,
    Strategy.SANDBOX
)


class RoutingError(MegagonError):

    code = "routing_error"


class ExecutionRouter:

    def __init__(
        self,
        registry: Mapping[
            Strategy,
            Mapping[str, Handler]
        ]
    ):

        self.registry = {
            key: dict(handlers)
            for key, handlers in registry.items()
        }

    def select(
        self,
        operation: str,
        allowed: frozenset[Strategy]
    ) -> Strategy:

        for strategy in PRIORITY:

            if operation in self.registry.get(
                strategy, {}
            ):

                if strategy not in allowed:

                    raise RoutingError(
                        f"Execution blocked for {strategy.value}."
                    )

                return strategy

        raise RoutingError(
            "No registered implementation for this operation."
        )

    def execute(
        self,
        operation: str | ExecutionRequest,
        data: pd.DataFrame,
        allowed: frozenset[Strategy]
    ):

        try:

            request = (
                operation
                if isinstance(operation, ExecutionRequest)
                else ExecutionRequest(operation=operation)
            )

        except ValidationError as exc:

            raise RoutingError(
                "Invalid operation name."
            ) from exc

        name = request.operation

        strategy = self.select(
            name,
            allowed
        )

        handler = self.registry[strategy][name]

        logger.info(
            "Selected strategy: %s",
            strategy.value
        )

        result = handler(data)

        try:

            schema = RESULT_SCHEMAS.get(name)

            if schema is not None:

                result = schema.model_validate(
                    result
                ).model_dump()

            response = ExecutionResult(
                strategy=strategy,
                result=result
            )

        except ValidationError as exc:

            raise RoutingError(
                "Handler returned an invalid result."
            ) from exc

        return response.model_dump(mode="json")


def dataset_summary(
    data: pd.DataFrame
) -> dict[str, int]:

    profile = profile_dataset(data)

    if profile.validation.status == "failed":

        raise MegagonError(
            "No usable values."
        )

    return {
        "rows": profile.validation.rows,
        "missing_cells": profile.missing_cells
    }


def city_summary(
    data: pd.DataFrame
) -> dict[str, int]:

    if "city" not in data.columns:

        raise MegagonError(
            "This operation requires a city column."
        )

    with duckdb.connect(
        ":memory:",
        config={"enable_external_access": False}
    ) as db:

        db.register(
            "customers",
            data[["city"]]
        )

        count, largest = db.execute("""
            SELECT
                count(*),
                coalesce(max(group_size), 0)
            FROM (
                SELECT count(*) AS group_size
                FROM customers
                WHERE trim(city) <> ''
                GROUP BY trim(city)
            ) AS cities
        """).fetchone()

    return {
        "cities": count,
        "largest_group_rows": largest
    }


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Run a registered dataset operation."
    )

    parser.add_argument(
        "file",
        type=Path
    )

    parser.add_argument("--sheet")

    parser.add_argument(
        "--operation",
        required=True
    )

    args = parser.parse_args()

    configure_logging()

    router = ExecutionRouter({

        Strategy.TOOL: {
            "dataset_summary": dataset_summary
        },

        Strategy.SQL: {
            "city_summary": city_summary
        },

    })

    allowed = frozenset({
        Strategy.TOOL,
        Strategy.SQL
    })

    try:

        data = DatasetReader().read(
            args.file,
            args.sheet
        )

        output = router.execute(
            args.operation,
            data,
            allowed
        )

    except MegagonError as exc:

        logger.warning(
            "Operation rejected",
            extra={"error_code": exc.code}
        )

        parser.exit(1, f"{exc}\n")

    except OSError:

        parser.exit(
            2,
            "Check file access.\n"
        )

    except duckdb.Error:

        parser.exit(
            1,
            "The registered SQL operation failed.\n"
        )

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
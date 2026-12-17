import argparse
import json
import logging
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.ingestion.dataset_validator import validate_dataset
from app.ml_engine.profiling.schema_detector import ColumnSchema, detect_schema


logger = logging.getLogger("megagon.profiling.columns")


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    suggested_type: str
    identifier_candidate: bool
    missing_count: int
    missing_percent: float
    distinct_count: int
    statistics: dict[str, int | str]


def _statistics(values: pd.Series, schema: ColumnSchema) -> dict[str, int | str]:
    if values.empty or schema.identifier_candidate:
        return {}

    if schema.suggested_type in {"integer", "number"}:
        try:
            numbers = values.map(Decimal)
        except InvalidOperation:
            return {"summary_status": "outside_decimal_range"}
        return {"min": str(numbers.min()), "max": str(numbers.max())}

    if schema.suggested_type == "boolean":
        true_count = int(values.str.lower().isin({"yes", "true"}).sum())
        return {
            "true_count": true_count,
            "false_count": len(values) - true_count,
        }

    if schema.suggested_type == "date":
        return {"earliest": values.min(), "latest": values.max()}

    lengths = values.str.len()
    return {"min_length": int(lengths.min()), "max_length": int(lengths.max())}


def profile_columns(data: pd.DataFrame) -> list[ColumnProfile]:
    profiles = []
    for (_, column), schema in zip(data.items(), detect_schema(data), strict=True):
        values = column.dropna().astype(str).str.strip()
        values = values[values.ne("")]
        missing = len(column) - len(values)

        profiles.append(
            ColumnProfile(
                name=schema.name,
                suggested_type=schema.suggested_type,
                identifier_candidate=schema.identifier_candidate,
                missing_count=missing,
                missing_percent=round(100 * missing / len(column), 2)
                if len(column) else 0.0,
                distinct_count=int(values.nunique()),
                statistics=_statistics(values, schema),
            )
        )
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile dataset columns.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--sheet", help="Excel worksheet name")
    args = parser.parse_args()
    configure_logging()

    try:
        data = DatasetReader().read(args.file, args.sheet)
    except DatasetReadError as exc:
        logger.warning("Dataset read failed", extra={"error_code": exc.code})
        parser.exit(2, f"{exc}\n")
    except OSError:
        logger.warning("File access failed", extra={"error_code": "file_access_error"})
        parser.exit(2, "Check the file path and permissions.\n")

    if validate_dataset(data).status == "failed":
        logger.warning("No usable values", extra={"error_code": "empty_dataset"})
        parser.exit(1, "The table contains no usable values.\n")

    profiles = profile_columns(data)
    print(json.dumps([asdict(profile) for profile in profiles], indent=2))
    logger.info("Column profiling completed")


if __name__ == "__main__":
    main()
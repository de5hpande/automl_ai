import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.ingestion.dataset_validator import validate_dataset


logger = logging.getLogger("megagon.profiling.schema")

INTEGER = r"[+-]?[0-9]+"
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
ISO_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    suggested_type: str
    nonblank: int
    identifier_candidate: bool


def _is_iso_date(value: str) -> bool:
    if re.fullmatch(ISO_DATE, value) is None:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _suggest_type(values: pd.Series, identifier: bool) -> str:
    if values.empty:
        return "unknown"
    if identifier or values.str.fullmatch(r"[+-]?0[0-9]+").any():
        return "text"
    if values.str.lower().isin({"yes", "no", "true", "false"}).all():
        return "boolean"
    if values.str.fullmatch(INTEGER).all():
        return "integer"
    if values.str.fullmatch(NUMBER).all():
        return "number"
    if values.map(_is_iso_date).all():
        return "date"
    return "text"


def detect_schema(data: pd.DataFrame) -> list[ColumnSchema]:
    result = []

    for name, column in data.items():
        name = str(name)

        # Recognize ID tokens in names such as customerID and customer_id.
        tokens = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
        identifier = bool(
            {"id", "uuid", "guid"} & set(re.findall(r"[a-z0-9]+", tokens))
        )

        values = column.dropna().astype(str).str.strip()
        values = values[values.ne("")]

        result.append(
            ColumnSchema(
                name,
                _suggest_type(values, identifier),
                len(values),
                identifier,
            )
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Suggest dataset column types.")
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

    print(json.dumps([asdict(item) for item in detect_schema(data)], indent=2))
    logger.info("Schema detection completed")


if __name__ == "__main__":
    main()
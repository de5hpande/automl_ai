import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader


logger = logging.getLogger("megagon.ingestion.validation")


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    columns: int
    blank_rows: int
    blank_columns: int

    @property
    def status(self) -> Literal["passed", "warning", "failed"]:
        if self.columns == 0 or self.blank_rows == self.rows:
            return "failed"
        if self.blank_rows or self.blank_columns:
            return "warning"
        return "passed"


def validate_dataset(data: pd.DataFrame) -> ValidationReport:
    """Count entirely blank rows and columns in a parsed table."""
    blank_rows = pd.Series(True, index=data.index, dtype=bool)
    blank_columns = 0

    for _, column in data.items():
        blank = column.isna() | column.map(
            lambda value: isinstance(value, str) and not value.strip()
        ).astype(bool)
        blank_rows &= blank
        blank_columns += int(blank.all())

    return ValidationReport(
        rows=len(data),
        columns=len(data.columns),
        blank_rows=int(blank_rows.sum()),
        blank_columns=blank_columns,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a parsed dataset.")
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

    report = validate_dataset(data)
    print(json.dumps({"status": report.status, **asdict(report)}, indent=2))

    if report.status == "failed":
        logger.warning("No usable values", extra={"error_code": "empty_dataset"})
        raise SystemExit(1)
    if report.status == "warning":
        logger.warning("Dataset contains blank rows or columns")
    else:
        logger.info("Dataset validation passed")


if __name__ == "__main__":
    main()
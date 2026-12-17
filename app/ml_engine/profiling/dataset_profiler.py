import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.ingestion.dataset_validator import ValidationReport, validate_dataset
from app.ml_engine.profiling.column_profiler import ColumnProfile, profile_columns


logger = logging.getLogger("megagon.profiling.dataset")


@dataclass(frozen=True)
class DatasetProfile:
    validation: ValidationReport
    missing_cells: int
    duplicate_rows: int | None
    columns: list[ColumnProfile]

    def to_dict(self) -> dict:
        report = asdict(self)
        report["validation"]["status"] = self.validation.status
        return report


def profile_dataset(data: pd.DataFrame) -> DatasetProfile:
    validation = validate_dataset(data)

    if validation.status == "failed":
        return DatasetProfile(
            validation=validation,
            missing_cells=validation.rows * validation.columns,
            duplicate_rows=None,
            columns=[],
        )

    columns = profile_columns(data)

    return DatasetProfile(
        validation=validation,
        missing_cells=sum(column.missing_count for column in columns),
        duplicate_rows=int(data.duplicated(keep="first").sum()),
        columns=columns,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a dataset profile as JSON.")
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

    report = profile_dataset(data)
    print(json.dumps(report.to_dict(), indent=2))

    if report.validation.status == "failed":
        logger.warning("No usable values", extra={"error_code": "empty_dataset"})
        raise SystemExit(1)
    if report.validation.status == "warning":
        logger.warning("Dataset profiled with blank rows or columns")
    else:
        logger.info("Dataset profiling completed")


if __name__ == "__main__":
    main()
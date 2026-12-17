import argparse
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging


logger = logging.getLogger("megagon.ingestion")


# Each format reader returns a table with its final column names.
FormatReader = Callable[[Path, str | None], pd.DataFrame]


def _use_first_row_as_header(raw: pd.DataFrame) -> pd.DataFrame:
    if len(raw) < 2:
        raise DatasetReadError("Expected a header and at least one data row.")

    headers = raw.iloc[0].fillna("").astype(str).str.strip()
    if headers.eq("").any() or headers.duplicated().any():
        raise DatasetReadError("Column names must be non-empty and unique.")

    data = raw.iloc[1:].reset_index(drop=True)
    data.columns = headers.tolist()
    return data


def _read_csv(path: Path, sheet: str | None) -> pd.DataFrame:
    if sheet is not None:
        raise DatasetReadError("--sheet only applies to Excel files.")

    try:
        raw = pd.read_csv(
            path, header=None, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetReadError("The file is empty.") from exc
    except ValueError as exc:
        raise DatasetReadError("Check the CSV contents and encoding.") from exc
    return _use_first_row_as_header(raw)


def _read_excel(path: Path, sheet: str | None) -> pd.DataFrame:
    try:
        with pd.ExcelFile(path, engine="openpyxl") as book:
            names = book.sheet_names
            if sheet is None and len(names) == 1:
                sheet = names[0]
            if sheet not in names:
                raise DatasetReadError(f"Choose a sheet with --sheet. Options: {names}")
            raw = book.parse(
                sheet_name=sheet, header=None, dtype=str, keep_default_na=False
            )
    except (ValueError, BadZipFile, KeyError, SyntaxError) as exc:
        raise DatasetReadError("Check the workbook contents and format.") from exc
    return _use_first_row_as_header(raw)


class DatasetReader:
    def __init__(self, extra_readers: Mapping[str, FormatReader] | None = None) -> None:
        self._readers: dict[str, FormatReader] = {
            ".csv": _read_csv,
            ".xlsx": _read_excel,
        }
        for suffix, reader in (extra_readers or {}).items():
            key = suffix.lower()
            if len(key) < 2 or not key.startswith(".") or key in self._readers:
                raise ValueError(f"Expected a unique file extension, got {suffix!r}.")
            self._readers[key] = reader

    def read(self, path: Path, sheet: str | None = None) -> pd.DataFrame:
        reader = self._readers.get(path.suffix.lower())
        if reader is None:
            supported = ", ".join(sorted(self._readers))
            raise DatasetReadError(f"Supported file extensions: {supported}")
        return reader(path, sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read a CSV or Excel dataset.")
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
        parser.exit(2, "Could not open the file. Check its path and permissions.\n")

    logger.info("Dataset read completed")
    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")


if __name__ == "__main__":
    main()

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.profiling.dataset_profiler import DatasetProfile, profile_dataset


logger = logging.getLogger("megagon.security.metadata")
SHAREABLE_TYPES = frozenset({"integer", "number", "boolean", "date", "text"})


@dataclass(frozen=True)
class MetadataPolicy:
    allowed_columns: frozenset[str] = frozenset()
    share_row_band: bool = False


class ModelMetadata(TypedDict, total=False):
    columns: list[dict[str, str]]
    row_band: str


def sanitize_metadata(profile: DatasetProfile, policy: MetadataPolicy) -> ModelMetadata:
    payload: ModelMetadata = {}
    if profile.validation.status == "failed":
        return payload

    columns = []
    for column in profile.columns:
        if column.name not in policy.allowed_columns or column.identifier_candidate:
            continue
        if column.suggested_type not in SHAREABLE_TYPES:
            continue
        columns.append({
            "alias": f"field_{len(columns) + 1}",
            "type": column.suggested_type,
        })

    if columns:
        payload["columns"] = columns

    if policy.share_row_band:
        rows = profile.validation.rows
        if rows < 100:
            payload["row_band"] = "1-99"
        elif rows < 1000:
            payload["row_band"] = "100-999"
        else:
            payload["row_band"] = "1000+"

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview metadata locally.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--sheet")
    parser.add_argument("--allow-column", action="append", default=[])
    parser.add_argument("--share-row-band", action="store_true")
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

    policy = MetadataPolicy(frozenset(args.allow_column), args.share_row_band)
    profile = profile_dataset(data)
    print(json.dumps(sanitize_metadata(profile, policy), indent=2))

    if profile.validation.status == "failed":
        logger.warning("No usable values", extra={"error_code": "empty_dataset"})
        raise SystemExit(1)

    logger.info("Metadata preview completed")


if __name__ == "__main__":
    main()
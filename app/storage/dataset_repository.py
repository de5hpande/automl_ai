import argparse
import json
import os
import re
import shutil

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4

from app.core.exceptions import MegagonError


class DatasetRepository(Protocol):

    def save(
        self,
        source: Path,
        dataset_id: str | None = None
    ) -> tuple[str, int]:
        ...

    def resolve(
        self,
        dataset_id: str,
        version: int
    ) -> Path:
        ...


class LocalDatasetRepository:

    def __init__(self, root: Path | None = None):

        self.root = (
            root or Path(
                os.getenv(
                    "MEGAGON_DATA_DIR",
                    "data/datasets"
                )
            )
        ).resolve()

    def _folder(self, dataset_id: str) -> Path:

        if not re.fullmatch(r"[a-f0-9]{32}", dataset_id):
            raise MegagonError(
                "Expected a 32-character dataset ID from Megagon."
            )

        folder = self.root / dataset_id

        if folder.is_symlink() or folder.resolve().parent != self.root:
            raise MegagonError(
                "Invalid dataset location."
            )

        return folder

    def save(
        self,
        source: Path,
        dataset_id: str | None = None
    ) -> tuple[str, int]:

        suffix = source.suffix.lower()

        if suffix not in {".csv", ".xlsx"} or not source.is_file():
            raise MegagonError(
                "Provide an existing CSV or XLSX file."
            )

        if dataset_id is None:

            dataset_id = uuid4().hex

            folder = self._folder(dataset_id)

            folder.mkdir(parents=True)

        else:

            folder = self._folder(dataset_id)

            self.resolve(dataset_id, 1)

        versions = [
            int(p.name)
            for p in folder.iterdir()
            if p.name.isdecimal()
        ]

        version = max(versions, default=0) + 1

        with TemporaryDirectory(
            dir=folder,
            prefix=".upload-"
        ) as tmp:

            staged = Path(tmp) / "snapshot"

            staged.mkdir()

            shutil.copyfile(
                source,
                staged / ("dataset" + suffix)
            )

            destination = folder / str(version)

            try:
                staged.rename(destination)

            except OSError as exc:

                if destination.exists():
                    raise MegagonError(
                        "Version already saved. Retry the upload."
                    ) from exc

                raise

        return dataset_id, version

    def resolve(
        self,
        dataset_id: str,
        version: int
    ) -> Path:

        if type(version) is not int or version < 1:
            raise MegagonError(
                "Version must be a positive integer."
            )

        folder = self._folder(dataset_id) / str(version)

        if folder.resolve() != folder:
            raise MegagonError(
                "Invalid version location."
            )

        for filename in ("dataset.csv", "dataset.xlsx"):

            path = folder / filename

            if path.is_file() and not path.is_symlink():
                return path

        raise MegagonError(
            "Dataset version not found."
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Save a local dataset version."
    )

    parser.add_argument("file", type=Path)

    parser.add_argument(
        "--dataset-id",
        help="Append to an existing dataset"
    )

    args = parser.parse_args()

    try:

        key, version = LocalDatasetRepository().save(
            args.file,
            args.dataset_id
        )

    except MegagonError as exc:
        parser.exit(1, f"{exc}\n")

    except OSError:
        parser.exit(
            2,
            "Check the source file and storage permissions.\n"
        )

    print(json.dumps({
        "dataset_id": key,
        "version": version
    }))


if __name__ == "__main__":
    main()
import os

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from langgraph.checkpoint.postgres import PostgresSaver

from app.core.exceptions import MegagonError


class CheckpointError(MegagonError):
    code = "checkpoint_error"


@contextmanager
def open_checkpointer() -> Iterator[PostgresSaver]:

    if not os.getenv("PGDATABASE") or not os.getenv("PGUSER"):

        raise CheckpointError(
            "Set PGDATABASE and PGUSER in .env."
        )

    try:

        with PostgresSaver.from_conn_string(
            "connect_timeout=5"
        ) as saver:

            yield saver

    except psycopg.errors.UndefinedTable as exc:

        raise CheckpointError(
            "Run the checkpoint setup command first."
        ) from exc

    except psycopg.Error as exc:

        raise CheckpointError(
            f"PostgreSQL {type(exc).__name__}. "
            "Check connection settings and permissions."
        ) from exc


def main() -> None:

    try:

        with open_checkpointer() as saver:

            saver.setup()

    except CheckpointError as exc:

        raise SystemExit(str(exc)) from None

    print("PostgreSQL checkpoint tables ready.")


if __name__ == "__main__":
    main()
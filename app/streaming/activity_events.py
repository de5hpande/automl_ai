import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal, TypedDict


EventType = Literal[
    "step.started",
    "step.completed",
    "step.failed"
]


class ActivityEvent(TypedDict):
    project_id: str
    run_id: str
    step_id: str
    event: EventType


@contextmanager
def activity(
    write: Callable[[ActivityEvent], None],
    project_id: str,
    run_id: str,
    step_id: str,
) -> Iterator[None]:

    def emit(event: EventType) -> None:

        write({
            "project_id": project_id,
            "run_id": run_id,
            "step_id": step_id,
            "event": event,
        })

    emit("step.started")

    try:
        yield

    except Exception:
        emit("step.failed")
        raise

    else:
        emit("step.completed")


if __name__ == "__main__":

    events: list[ActivityEvent] = []

    with activity(
        events.append,
        "demo",
        "run_1",
        "read"
    ):
        pass

    print(json.dumps(events, indent=2))
import json
import logging
import os
import secrets
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Security, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from app.agent.checkpointer import open_checkpointer
from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.security.metadata_sanitizer import MetadataPolicy
from app.storage.dataset_repository import LocalDatasetRepository


logger = logging.getLogger("megagon.api")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def authenticate(key: str | None = Security(key_header)) -> None:
    expected = os.getenv("MEGAGON_API_KEY")
    if not expected:
        raise HTTPException(503, "Configure MEGAGON_API_KEY.")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API key.")


router = APIRouter(dependencies=[Depends(authenticate)])


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    version: int = Field(gt=0, strict=True)
    sheet: str | None = None


class GoalReply(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    goal: str = Field(min_length=1, max_length=2000)


@router.post("/datasets", status_code=201)
def upload(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise HTTPException(415, "Upload a CSV or XLSX file.")
    if not file.size:
        raise HTTPException(422, "Empty file.")
    with TemporaryDirectory() as directory:
        source = Path(directory) / ("upload" + suffix)
        with source.open("wb") as target:
            shutil.copyfileobj(file.file, target)
        key, version = LocalDatasetRepository().save(source)
    return {"dataset_id": key, "version": version}


def config_for(run_id: UUID):
    return {"configurable": {"thread_id": "api:" + run_id.hex}}


def workflow(saver, sheet=None):
    return build_graph(
        None, MetadataPolicy(), repository=LocalDatasetRepository(),
        sheet=sheet, checkpointer=saver, live=False,
    )


def public_state(snapshot):
    if not snapshot.values:
        raise HTTPException(404, "Run not found.")
    values = snapshot.values
    return {
        "run_id": values["run_id"],
        "step": values["current_step"],
        "summary": values.get("understanding", {}).get("summary"),
        "question": snapshot.interrupts[0].value if snapshot.interrupts else None,
        "goal": values.get("goal"),
    }


@router.post("/runs", responses={200: {"content": {"application/x-ndjson": {}}}})
def start_run(body: RunRequest):
    LocalDatasetRepository().resolve(body.dataset_id, body.version)
    run_id = uuid4()
    config = config_for(run_id)
    state = initial_state("local", run_id.hex, body.model_dump(exclude={"sheet"}))

    def stream():
        try:
            with open_checkpointer() as saver:
                graph = workflow(saver, body.sheet)
                yield json.dumps({"event": "run.started", "run_id": run_id.hex}) + "\n"
                for event in graph.stream(state, config, stream_mode="custom", durability="sync"):
                    yield json.dumps(event) + "\n"
                result = public_state(graph.get_state(config))
                yield json.dumps({"event": "goal.required", **result}) + "\n"
        except Exception as exc:
            logger.error("Run failed: %s", type(exc).__name__)
            yield json.dumps({"event": "run.failed", "run_id": run_id.hex}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@router.get("/runs/{run_id}")
def get_run(run_id: UUID):
    with open_checkpointer() as saver:
        return public_state(workflow(saver).get_state(config_for(run_id)))


@router.post("/runs/{run_id}/resume")
def resume(run_id: UUID, body: GoalReply):
    config = config_for(run_id)
    with open_checkpointer() as saver:
        # This session lock is released when the request's connection closes.
        saver.conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (run_id.hex,))
        graph = workflow(saver)
        snapshot = graph.get_state(config)
        current = public_state(snapshot)
        if current["step"] == "goal_received" and current["goal"] == body.goal:
            return current
        if snapshot.next != ("collect_goal",) or not snapshot.interrupts:
            raise HTTPException(409, "No pending goal question.")
        graph.invoke(Command(resume=body.goal), config, durability="sync")
        return public_state(graph.get_state(config))

# import argparse
# import logging
# from functools import partial
# from pathlib import Path
# from uuid import uuid4

# from langchain_core.messages import AIMessage, HumanMessage
# from langgraph.checkpoint.memory import InMemorySaver
# from langgraph.config import get_stream_writer
# from langgraph.graph import END, START, StateGraph
# from langgraph.types import Command, interrupt

# from app.agent.nodes.dataset_understanding import understand_dataset
# from app.agent.state import AgentState, initial_state
# from app.core.exceptions import MegagonError
# from app.core.logger import configure_logging
# from app.ml_engine.ingestion.dataset_reader import DatasetReader
# from app.ml_engine.profiling.dataset_profiler import profile_dataset
# from app.providers.llm.provider import create_chat_model
# from app.security.metadata_sanitizer import MetadataPolicy, sanitize_metadata
# from app.streaming.activity_events import activity
# from langgraph.checkpoint.base import BaseCheckpointSaver
# from app.agent.checkpointer import open_checkpointer

# logger = logging.getLogger("megagon.agent.graph")


# def collect_goal(state: AgentState) -> dict:
#     question = state["understanding"]["question"]
#     while True:
#         answer = interrupt(question)
#         if isinstance(answer, str) and answer.strip():
#             break
#         question = "Please enter a prediction goal."

#     return {
#         "goal": answer.strip(),
#         "messages": [HumanMessage(content=answer.strip())],
#         "current_step": "goal_received",
#     }


# def build_graph(
#     path: Path, policy: MetadataPolicy, *, sheet: str | None = None, live: bool = False , checkpointer: BaseCheckpointSaver | None = None,
# ):
#     def analyze(state: AgentState) -> dict:
#         step = partial(activity, get_stream_writer(), state["project_id"], state["run_id"])
#         with step("read"):
#             data = DatasetReader().read(path, sheet)
#         with step("profile"):
#             profile = profile_dataset(data)
#             checks = profile.validation
#             if checks.status == "failed":
#                 raise MegagonError("The dataset has no usable values.")

#         summary = (
#             f"Found {checks.rows} rows and {checks.columns} columns. "
#             f"Missing cells: {profile.missing_cells}. "
#             f"Duplicate rows: {profile.duplicate_rows}."
#         )
#         question = "What would you like to predict?"
#         with step("sanitize"):
#             metadata = sanitize_metadata(profile, policy)
#             if live and not metadata.get("columns"):
#                 raise MegagonError("Live mode requires an approved field.")
#         if live:
#             with step("understand"):
#                 try:
#                     result = understand_dataset(profile, policy, create_chat_model())
#                 except Exception as exc:
#                     logger.error("Model call failed: %s", type(exc).__name__)
#                     raise MegagonError("Check LLM configuration and availability.") from exc
#             summary += " " + result.summary
#             question = result.question

#         return {
#             "current_step": "awaiting_goal",
#             "understanding": {"summary": summary, "question": question},
#             "messages": [AIMessage(content=f"{summary} {question}")],
#         }

#     builder = StateGraph(AgentState)
#     builder.add_node("analyze", analyze)
#     builder.add_node("collect_goal", collect_goal)
#     builder.add_edge(START, "analyze")
#     builder.add_edge("analyze", "collect_goal")
#     builder.add_edge("collect_goal", END)
#     return builder.compile(checkpointer=checkpointer if checkpointer else InMemorySaver())


# def main() -> None:
#     parser = argparse.ArgumentParser(description="Run one dataset conversation.")
#     parser.add_argument("file", type=Path)
#     parser.add_argument("--sheet")
#     parser.add_argument("--allow-column", action="append", default=[])
#     parser.add_argument("--live", action="store_true")
#     args = parser.parse_args()
#     configure_logging()

#     policy = MetadataPolicy(allowed_columns=frozenset(args.allow_column))
#     graph = build_graph(args.file, policy, sheet=args.sheet, live=args.live)
#     run_id = uuid4().hex
#     state = initial_state("local", run_id, {"dataset_id": uuid4().hex, "version": 1})
#     config = {"configurable": {"thread_id": run_id}}

#     try:
#         request = state
#         while True:
#             question = None
#             for mode, event in graph.stream(
#                 request, config, stream_mode=["custom", "updates"]
#             ):
#                 if mode == "custom":
#                     print(event["step_id"], event["event"], flush=True)
#                 elif "analyze" in event:
#                     print(event["analyze"]["understanding"]["summary"])
#                 elif "__interrupt__" in event:
#                     question = event["__interrupt__"][0].value

#             if question is None:
#                 break
#             reply = input(f"Megagon: {question}\nYou: ")
#             request = Command(resume=reply)

#         result = graph.get_state(config).values
#     except EOFError:
#         parser.exit(1, "Input closed before a goal was received.\n")
#     except OSError:
#         parser.exit(2, "Check the file path and permissions.\n")
#     except MegagonError as exc:
#         parser.exit(1, f"{exc}\n")

#     print("Goal:", result["goal"])
#     print("Current step:", result["current_step"])


# if __name__ == "__main__":
#     main()

import argparse
import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.checkpointer import open_checkpointer
from app.agent.nodes.dataset_understanding import understand_dataset
from app.agent.state import AgentState, initial_state
from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.profiling.dataset_profiler import profile_dataset
from app.providers.llm.provider import create_chat_model
from app.security.metadata_sanitizer import MetadataPolicy, sanitize_metadata
from app.streaming.activity_events import activity


logger = logging.getLogger("megagon.agent.graph")


def collect_goal(state: AgentState) -> dict:
    question = state["understanding"]["question"]
    while True:
        answer = interrupt(question)
        if isinstance(answer, str) and answer.strip():
            break
        question = "Please enter a prediction goal."

    return {
        "goal": answer.strip(),
        "messages": [HumanMessage(content=answer.strip())],
        "current_step": "goal_received",
    }


def build_graph(
    path: Path | None,
    policy: MetadataPolicy,
    *,
    sheet: str | None = None,
    live: bool = False,
    checkpointer: BaseCheckpointSaver | None = None,
):
    def analyze(state: AgentState) -> dict:
        if path is None:
            raise MegagonError("A new run requires a dataset file.")
        step = partial(activity, get_stream_writer(), state["project_id"], state["run_id"])
        with step("read"):
            data = DatasetReader().read(path, sheet)
        with step("profile"):
            profile = profile_dataset(data)
            checks = profile.validation
            if checks.status == "failed":
                raise MegagonError("The dataset has no usable values.")

        summary = (
            f"Found {checks.rows} rows and {checks.columns} columns. "
            f"Missing cells: {profile.missing_cells}. "
            f"Duplicate rows: {profile.duplicate_rows}."
        )
        question = "What would you like to predict?"
        with step("sanitize"):
            metadata = sanitize_metadata(profile, policy)
            if live and not metadata.get("columns"):
                raise MegagonError("Live mode requires an approved field.")
        if live:
            with step("understand"):
                try:
                    result = understand_dataset(profile, policy, create_chat_model())
                except Exception as exc:
                    logger.error("Model call failed: %s", type(exc).__name__)
                    raise MegagonError("Check LLM configuration and availability.") from exc
            summary += " " + result.summary
            question = result.question

        return {
            "current_step": "awaiting_goal",
            "understanding": {"summary": summary, "question": question},
            "messages": [AIMessage(content=f"{summary} {question}")],
        }

    builder = StateGraph(AgentState)
    builder.add_node("analyze", analyze)
    builder.add_node("collect_goal", collect_goal)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "collect_goal")
    builder.add_edge("collect_goal", END)
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


def run_conversation(args: argparse.Namespace, saver: BaseCheckpointSaver) -> None:
    policy = MetadataPolicy(allowed_columns=frozenset(args.allow_column))
    graph = build_graph(args.file, policy, sheet=args.sheet, live=args.live, checkpointer=saver)
    run_id = args.resume or uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    print("Run ID:", run_id, flush=True)

    if args.resume:
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise MegagonError("Run ID not found in this database.")
        if snapshot.values.get("project_id") != "local":
            raise MegagonError("This CLI only supports local demo runs.")
        if snapshot.next != ("collect_goal",) or not snapshot.interrupts:
            raise MegagonError("This run has no pending goal question.")
        print(snapshot.values["understanding"]["summary"])
        question = snapshot.interrupts[0].value
        request = Command(resume=input(f"Megagon: {question}\nYou: "))
    else:
        request = initial_state("local", run_id, {"dataset_id": uuid4().hex, "version": 1})

    while True:
        question = None
        for mode, event in graph.stream(
            request, config, stream_mode=["custom", "updates"], durability="sync"
        ):
            if mode == "custom":
                print(event["step_id"], event["event"], flush=True)
            elif "analyze" in event:
                print(event["analyze"]["understanding"]["summary"])
            elif "__interrupt__" in event:
                question = event["__interrupt__"][0].value

        if question is None:
            break
        if args.pause:
            print("Megagon:", question)
            print("Saved. Resume with --resume", run_id)
            return
        request = Command(resume=input(f"Megagon: {question}\nYou: "))

    result = graph.get_state(config).values
    print("Goal:", result["goal"])
    print("Current step:", result["current_step"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or resume a dataset conversation.")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--sheet")
    parser.add_argument("--allow-column", action="append", default=[])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--postgres", action="store_true")
    parser.add_argument("--pause", action="store_true", help="Save and exit at the goal question")
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args()
    configure_logging()

    if bool(args.file) == bool(args.resume):
        parser.error("Provide either a dataset file or --resume RUN_ID.")
    if args.resume and (args.sheet or args.allow_column or args.live or args.pause):
        parser.error("Use --resume RUN_ID alone to answer a saved question.")

    persistent = args.postgres or args.pause or args.resume
    context = open_checkpointer() if persistent else nullcontext(InMemorySaver())
    try:
        with context as saver:
            run_conversation(args, saver)
    except EOFError:
        parser.exit(1, "Input closed before a goal was received.\n")
    except OSError:
        parser.exit(2, "Check the file path and permissions.\n")
    except MegagonError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

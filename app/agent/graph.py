import argparse
import logging
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.nodes.dataset_understanding import understand_dataset
from app.agent.state import AgentState, initial_state
from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.profiling.dataset_profiler import profile_dataset
from app.providers.llm.provider import create_chat_model
from app.security.metadata_sanitizer import (
    MetadataPolicy,
    sanitize_metadata,
)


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
        "messages": [
            HumanMessage(content=answer.strip())
        ],
        "current_step": "goal_received",
    }


def build_graph(
    path: Path,
    policy: MetadataPolicy,
    *,
    sheet: str | None = None,
    live: bool = False
):

    def analyze(state: AgentState) -> dict:

        data = DatasetReader().read(path, sheet)

        profile = profile_dataset(data)

        checks = profile.validation

        if checks.status == "failed":
            raise MegagonError(
                "The dataset has no usable values."
            )

        summary = (
            f"Found {checks.rows} rows and "
            f"{checks.columns} columns. "
            f"Missing cells: {profile.missing_cells}. "
            f"Duplicate rows: {profile.duplicate_rows}."
        )

        question = "What would you like to predict?"

        metadata = sanitize_metadata(profile, policy)

        if live:

            if not metadata.get("columns"):
                raise MegagonError(
                    "Live mode requires an approved field."
                )

            try:
                result = understand_dataset(
                    profile,
                    policy,
                    create_chat_model()
                )

            except Exception as exc:
                logger.error(
                    "Model call failed: %s",
                    type(exc).__name__
                )

                raise MegagonError(
                    "Check LLM configuration and availability."
                ) from exc

            summary += " " + result.summary

            question = result.question

        return {
            "current_step": "awaiting_goal",

            "understanding": {
                "summary": summary,
                "question": question,
            },

            "messages": [
                AIMessage(
                    content=f"{summary} {question}"
                )
            ],
        }

    builder = StateGraph(AgentState)

    builder.add_node("analyze", analyze)

    builder.add_node("collect_goal", collect_goal)

    builder.add_edge(START, "analyze")

    builder.add_edge("analyze", "collect_goal")

    builder.add_edge("collect_goal", END)

    return builder.compile(
        checkpointer=InMemorySaver()
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Run one dataset conversation."
    )

    parser.add_argument("file", type=Path)

    parser.add_argument("--sheet")

    parser.add_argument(
        "--allow-column",
        action="append",
        default=[]
    )

    parser.add_argument(
        "--live",
        action="store_true"
    )

    args = parser.parse_args()

    configure_logging()

    policy = MetadataPolicy(
        allowed_columns=frozenset(args.allow_column)
    )

    graph = build_graph(
        args.file,
        policy,
        sheet=args.sheet,
        live=args.live
    )

    run_id = uuid4().hex

    state = initial_state(
        "local",
        run_id,
        {
            "dataset_id": uuid4().hex,
            "version": 1
        }
    )

    config = {
        "configurable": {
            "thread_id": run_id
        }
    }

    try:
        result = graph.invoke(state, config)

        print(result["understanding"]["summary"])

        while result.get("__interrupt__"):

            question = result["__interrupt__"][0].value

            reply = input(
                f"Megagon: {question}\nYou: "
            )

            result = graph.invoke(
                Command(resume=reply),
                config
            )

    except EOFError:
        parser.exit(
            1,
            "Input closed before a goal was received.\n"
        )

    except OSError:
        parser.exit(
            2,
            "Check the file path and permissions.\n"
        )

    except MegagonError as exc:
        parser.exit(1, f"{exc}\n")

    print("Goal:", result["goal"])

    print("Current step:", result["current_step"])


if __name__ == "__main__":
    main()
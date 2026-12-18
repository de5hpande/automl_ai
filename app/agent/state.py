# import json
# import logging
# from typing import Literal

# from langchain_core.messages import AIMessage, HumanMessage
# from langgraph.checkpoint.memory import InMemorySaver
# from langgraph.graph import END, START, MessagesState, StateGraph
# from typing_extensions import NotRequired, TypedDict

# from app.core.logger import configure_logging


# logger = logging.getLogger("megagon.agent.state")


# class DatasetRef(TypedDict):
#     dataset_id: str
#     version: int


# class AgentState(MessagesState):

#     analysis_intent: NotRequired[dict]
#     analysis_result: NotRequired[dict]
#     project_id: str
#     run_id: str
#     dataset: DatasetRef
#     current_step: str

#     goal: NotRequired[str]
#     profile_ref: NotRequired[str]
#     understanding: NotRequired[dict[str, str]]

#     pending_approval_id: NotRequired[str | None]

#     training_status: NotRequired[
#         Literal[
#             "queued",
#             "running",
#             "completed",
#             "failed"
#         ]
#     ]

#     evaluation_ref: NotRequired[str]


# def initial_state(
#     project_id: str,
#     run_id: str,
#     dataset: DatasetRef
# ) -> AgentState:

#     return {
#         "project_id": project_id,
#         "run_id": run_id,
#         "dataset": dataset,
#         "current_step": "uploaded",
#         "messages": [],
#     }


# def main() -> None:

#     configure_logging()

#     def check_goal(state: AgentState) -> dict:

#         if state.get("goal", "").strip():
#             return {
#                 "current_step": "goal_received"
#             }

#         return {
#             "current_step": "awaiting_goal",
#             "messages": [
#                 AIMessage(
#                     content="What would you like to predict?"
#                 )
#             ],
#         }

#     builder = StateGraph(AgentState)

#     builder.add_node("check_goal", check_goal)

#     builder.add_edge(START, "check_goal")
#     builder.add_edge("check_goal", END)

#     graph = builder.compile(
#         checkpointer=InMemorySaver()
#     )

#     state = initial_state(
#         "project_001",
#         "run_001",
#         {
#             "dataset_id": "customers",
#             "version": 1
#         }
#     )

#     config = {
#         "configurable": {
#             "thread_id": state["run_id"]
#         }
#     }

#     first = graph.invoke(state, config)

#     print("After upload:", first["current_step"])
#     print("Megagon:", first["messages"][-1].content)

#     goal = (
#         "Predict which customers will leave "
#         "in the next 30 days."
#     )

#     update = {
#         "goal": goal,
#         "messages": [
#             HumanMessage(content=goal)
#         ]
#     }

#     second = graph.invoke(update, config)

#     print("After reply:", second["current_step"])
#     print("Messages:", len(second["messages"]))
#     print("Dataset:", json.dumps(second["dataset"]))

#     logger.info("State demo completed")


# if __name__ == "__main__":
#     main()

import json
import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from typing_extensions import NotRequired, TypedDict

from app.core.logger import configure_logging


logger = logging.getLogger("megagon.agent.state")


class DatasetRef(TypedDict):
    dataset_id: str
    version: int


class AgentState(MessagesState):
    project_id: str
    run_id: str
    dataset: DatasetRef
    current_step: str
    goal: NotRequired[str]
    analysis_intent: NotRequired[dict]
    analysis_result: NotRequired[dict]
    profile_ref: NotRequired[str]
    understanding: NotRequired[dict[str, str]]
    pending_approval_id: NotRequired[str | None]
    training_status: NotRequired[Literal["queued", "running", "completed", "failed"]]
    evaluation_ref: NotRequired[str]


def initial_state(project_id: str, run_id: str, dataset: DatasetRef) -> AgentState:
    return {
        "project_id": project_id,
        "run_id": run_id,
        "dataset": dataset,
        "current_step": "uploaded",
        "messages": [],
    }


def main() -> None:
    configure_logging()

    def check_goal(state: AgentState) -> dict:
        if state.get("goal", "").strip():
            return {"current_step": "goal_received"}
        return {
            "current_step": "awaiting_goal",
            "messages": [AIMessage(content="What would you like to predict?")],
        }

    builder = StateGraph(AgentState)
    builder.add_node("check_goal", check_goal)
    builder.add_edge(START, "check_goal")
    builder.add_edge("check_goal", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    state = initial_state(
        "project_001", "run_001", {"dataset_id": "customers", "version": 1}
    )
    config = {"configurable": {"thread_id": state["run_id"]}}
    first = graph.invoke(state, config)
    print("After upload:", first["current_step"])
    print("Megagon:", first["messages"][-1].content)

    goal = "Predict which customers will leave in the next 30 days."
    update = {"goal": goal, "messages": [HumanMessage(content=goal)]}
    second = graph.invoke(update, config)
    print("After reply:", second["current_step"])
    print("Messages:", len(second["messages"]))
    print("Dataset:", json.dumps(second["dataset"]))
    logger.info("State demo completed")


if __name__ == "__main__":
    main()

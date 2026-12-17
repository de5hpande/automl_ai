import argparse
import json
import logging
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from app.core.exceptions import DatasetReadError
from app.core.logger import configure_logging
from app.ml_engine.ingestion.dataset_reader import DatasetReader
from app.ml_engine.profiling.dataset_profiler import (
    DatasetProfile,
    profile_dataset,
)
from app.security.metadata_sanitizer import (
    MetadataPolicy,
    sanitize_metadata,
)


logger = logging.getLogger("megagon.agent.understanding")


PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Describe only the shared field types in one sentence. "
        "Ask one question about the user's prediction goal. "
        "Never infer business meanings, data quality or a target "
        "from types alone."
    ),
    (
        "human",
        "Approved metadata: {metadata}"
    ),
])


class Understanding(BaseModel):
    summary: str
    question: str


def understand_dataset(
    profile: DatasetProfile,
    policy: MetadataPolicy,
    model: BaseChatModel
) -> Understanding:

    metadata = sanitize_metadata(profile, policy)

    if not metadata.get("columns"):
        raise ValueError("No approved fields for analysis.")

    chain = PROMPT | model.with_structured_output(Understanding)

    result = chain.invoke({
        "metadata": json.dumps(metadata)
    })

    if not isinstance(result, Understanding):
        raise ValueError("Invalid model response.")

    return result


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Preview or explain dataset metadata."
    )

    parser.add_argument("file", type=Path)
    parser.add_argument("--sheet")
    parser.add_argument(
        "--allow-column",
        action="append",
        default=[]
    )
    parser.add_argument(
        "--share-row-band",
        action="store_true"
    )
    parser.add_argument(
        "--model",
        help="Enable live inference, e.g. openai:gpt-4.1-mini"
    )

    args = parser.parse_args()

    configure_logging()

    try:
        data = DatasetReader().read(
            args.file,
            args.sheet
        )

    except DatasetReadError as exc:
        logger.warning(
            "Dataset read failed",
            extra={"error_code": exc.code}
        )
        parser.exit(2, f"{exc}\n")

    except OSError:
        parser.exit(
            2,
            "Check the file path and permissions.\n"
        )

    profile = profile_dataset(data)

    if profile.validation.status == "failed":
        parser.exit(1, "No usable data.\n")

    policy = MetadataPolicy(
        frozenset(args.allow_column),
        args.share_row_band
    )

    metadata = sanitize_metadata(profile, policy)

    if not args.model:
        print(json.dumps(metadata, indent=2))
        return

    if not metadata.get("columns"):
        parser.exit(
            1,
            "Select a permitted field with --allow-column.\n"
        )

    try:
        model = init_chat_model(
            args.model,
            timeout=30,
            max_retries=1
        )

        result = understand_dataset(
            profile,
            policy,
            model
        )

    except Exception as exc:
        logger.error(
            "Inference failed: %s",
            type(exc).__name__
        )
        parser.exit(
            1,
            "Check model configuration, credentials and availability.\n"
        )

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
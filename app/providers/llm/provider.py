import logging
import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging


logger = logging.getLogger("megagon.providers.llm")


class LLMConfigError(MegagonError):
    code = "llm_config_error"


class LLMSettings(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        str_strip_whitespace=True
    )

    model: str = Field(
        pattern=r"^[a-zA-Z0-9_-]+:\S+$"
    )

    timeout_seconds: int = Field(gt=0)

    max_retries: int = Field(ge=0)


def load_settings(
    model: str | None = None
) -> LLMSettings:

    try:
        return LLMSettings.model_validate({
            "model": model or os.getenv("LLM_MODEL", ""),
            "timeout_seconds": os.getenv(
                "LLM_TIMEOUT_SECONDS", "30"
            ),
            "max_retries": os.getenv(
                "LLM_MAX_RETRIES", "1"
            ),
        })

    except ValidationError as exc:

        fields = ", ".join(
            str(error["loc"][0])
            for error in exc.errors()
        )

        raise LLMConfigError(
            f"Invalid LLM settings: {fields}"
        ) from exc


def create_chat_model(
    model: str | None = None
) -> BaseChatModel:

    settings = load_settings(model)

    try:
        return init_chat_model(
            settings.model,
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )

    except (ImportError, ValueError) as exc:
        raise LLMConfigError(
            "Check the model name and provider package."
        ) from exc


def main() -> None:

    configure_logging()

    try:
        settings = load_settings()

    except LLMConfigError as exc:

        logger.error(
            str(exc),
            extra={"error_code": exc.code}
        )

        raise SystemExit(2) from None

    print(settings.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
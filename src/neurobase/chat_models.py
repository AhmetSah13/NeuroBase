"""LangChain chat models and validated structured output."""

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.utils.json import parse_partial_json
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from neurobase.config import get_settings
from neurobase.llm import LLMUnavailableError, supports_thinking

logger = logging.getLogger(__name__)

STRUCTURED_OUTPUT_ATTEMPTS = 2


class InvalidOutputError(LLMUnavailableError):
    """The model answered too slowly or never produced valid structured output."""


async def build_chat_model(model: str | None = None, temperature: float = 0) -> BaseChatModel:
    """Build the named local model, or the configured provider when no model is named."""
    settings = get_settings()
    if model is None and settings.llm_provider != "ollama":
        return _build_cloud_model(temperature)

    model = model or settings.llm_model
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            reasoning = await supports_thinking(client, model)
    except httpx.HTTPError as exc:
        raise LLMUnavailableError("Ollama is not reachable.") from exc
    if reasoning is None:
        raise LLMUnavailableError(f"Model '{model}' is not installed in Ollama.")
    return ChatOllama(
        model=model,
        base_url=settings.ollama_url,
        temperature=temperature,
        reasoning=reasoning,
        num_ctx=settings.llm_context_tokens,
        num_predict=settings.agent_max_output_tokens,
        client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


def _build_cloud_model(temperature: float) -> BaseChatModel:
    """Not verified against the real services."""
    settings = get_settings()
    openai = settings.llm_provider == "openai"
    key = settings.openai_api_key if openai else settings.gemini_api_key
    if key is None or not settings.cloud_model:
        raise LLMUnavailableError(
            f"The {settings.llm_provider} provider needs an API key and NEUROBASE_CLOUD_MODEL."
        )
    try:
        if openai:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=settings.cloud_model, api_key=key, temperature=temperature)
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.cloud_model, google_api_key=key, temperature=temperature
        )
    except ImportError as exc:
        raise LLMUnavailableError("Hosted providers need `uv sync --extra cloud`.") from exc


def _with_json_schema(model: BaseChatModel, schema: type[BaseModel], think: bool) -> Runnable:
    json_schema = schema.model_json_schema()
    if isinstance(model, ChatOllama):
        options = {} if think else {"reasoning": False}
        return model.bind(format=json_schema, **options)
    if type(model).__name__ == "ChatOpenAI":
        named = {"name": schema.__name__, "schema": json_schema}
        return model.bind(response_format={"type": "json_schema", "json_schema": named})
    return model.bind(response_mime_type="application/json", response_json_schema=json_schema)


async def generate_structured[T: BaseModel](
    model: BaseChatModel,
    messages: Sequence[Any],
    schema: type[T],
    on_partial: Callable[[dict[str, Any]], None] | None = None,
    *,
    think: bool = True,
    explain_schema: bool = True,
    callbacks: list[Any] | None = None,
) -> T:
    """Stream JSON, validate it, and retry once with the error before giving up.

    Inside a graph the model calls inherit its callbacks, so `callbacks` is for use outside one.
    """
    config: RunnableConfig | None = {"callbacks": callbacks} if callbacks else None
    runnable = _with_json_schema(model, schema, think)
    if explain_schema:
        # Ollama enforces the schema as a grammar but does not show it to the model.
        described = json.dumps(schema.model_json_schema())
        messages = [
            {"role": "system", "content": f"Reply with JSON following this schema: {described}"},
            *messages,
        ]
    conversation = list(messages)
    for attempt in range(1, STRUCTURED_OUTPUT_ATTEMPTS + 1):
        try:
            async with asyncio.timeout(get_settings().agent_call_timeout_seconds):
                raw, done_reason = await _stream_json(runnable, conversation, on_partial, config)
        except TimeoutError as exc:
            raise InvalidOutputError("The model took too long to answer.") from exc
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            logger.warning("%s attempt %d was invalid (%s)", schema.__name__, attempt, done_reason)
            if done_reason == "length":
                # It reasoned until the token limit and would do so again.
                runnable, conversation = _with_json_schema(model, schema, think=False), messages
                continue
            correction = f"Your previous reply was invalid: {str(exc)[:500]}\nReply again."
            conversation = [*messages, {"role": "user", "content": correction}]
    raise InvalidOutputError("The model did not return a valid structured response.")


async def _stream_json(
    runnable: Runnable,
    messages: Sequence[Any],
    on_partial: Callable[[dict[str, Any]], None] | None,
    config: RunnableConfig | None,
) -> tuple[str, str | None]:
    raw, done_reason, last = "", None, None
    async for chunk in runnable.astream(messages, config):
        raw += chunk.text
        done_reason = chunk.response_metadata.get("done_reason", done_reason)
        if not on_partial or not chunk.text:
            continue
        try:
            partial = parse_partial_json(raw)
        except ValueError:
            continue
        if isinstance(partial, dict) and partial != last:
            last = partial
            on_partial(partial)
    return raw, done_reason

"""Minimal Ollama client."""

from dataclasses import dataclass
from typing import Any

import httpx

from neurobase import tracing
from neurobase.config import get_settings


class LLMUnavailableError(RuntimeError):
    """Ollama cannot serve the request. The message is safe to show to the user."""


@dataclass(frozen=True)
class Completion:
    content: str
    prompt_tokens: int
    output_tokens: int
    tokens_per_second: float | None


async def chat(
    model: str, messages: list[dict[str, str]], schema: dict[str, Any], temperature: float
) -> Completion:
    settings = get_settings()
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {
            "num_ctx": settings.llm_context_tokens,
            "num_predict": settings.llm_max_output_tokens,
            "temperature": temperature,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            # Thinking-only models such as qwen3:4b (2507) give wrong structured answers when
            # thinking is off, and Ollama rejects think=true for models without the capability.
            if (thinking := await supports_thinking(client, model)) is not None:
                payload["think"] = thinking
            with tracing.observe(
                "ollama-chat", "generation", model=model, input=messages
            ) as generation:
                response = await client.post(f"{settings.ollama_url}/api/chat", json=payload)
                if generation and response.is_success:
                    _record(generation, response.json())
    except httpx.TimeoutException as exc:
        raise LLMUnavailableError("Ollama timed out.") from exc
    except httpx.HTTPError as exc:
        raise LLMUnavailableError("Ollama is not reachable.") from exc

    if response.status_code == httpx.codes.NOT_FOUND:
        raise LLMUnavailableError(f"Model '{model}' is not installed in Ollama.")
    if response.is_error:
        raise LLMUnavailableError(f"Ollama returned HTTP {response.status_code}.")

    body = response.json()
    if body.get("done_reason") == "length":
        # Not the same as missing evidence, so it must not be reported as such.
        raise LLMUnavailableError("The model reached its output limit before finishing an answer.")
    output_tokens = body.get("eval_count", 0)
    seconds = body.get("eval_duration", 0) / 1e9
    return Completion(
        content=body["message"]["content"],
        prompt_tokens=body.get("prompt_eval_count", 0),
        output_tokens=output_tokens,
        tokens_per_second=round(output_tokens / seconds, 1) if seconds else None,
    )


def _record(generation: Any, body: dict[str, Any]) -> None:
    generation.update(
        output=body["message"]["content"],
        usage_details={
            "input": body.get("prompt_eval_count", 0),
            "output": body.get("eval_count", 0),
        },
    )


async def supports_thinking(client: httpx.AsyncClient, model: str) -> bool | None:
    """Return whether the model can reason, or None when Ollama does not say."""
    show = await client.post(f"{get_settings().ollama_url}/api/show", json={"model": model})
    return "thinking" in show.json().get("capabilities", []) if show.is_success else None


async def installed_models() -> list[str] | None:
    """Return installed model names, or None when Ollama is not reachable."""
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{get_settings().ollama_url}/api/tags")
            response.raise_for_status()
    except httpx.HTTPError:
        return None
    return sorted(model["name"] for model in response.json()["models"])

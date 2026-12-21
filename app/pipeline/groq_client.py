"""Shared Groq client helper with automatic model fallback on 404/access restrictions."""

import logging
import time
from typing import Any

from openai import NotFoundError, OpenAI, RateLimitError

from app.config import get_settings

logger = logging.getLogger(__name__)

_CACHED_TEXT_MODEL: str | None = None
_CACHED_VISION_MODEL: str | None = None

_NON_CHAT_KEYWORDS = ("whisper", "tts", "orpheus", "guard", "safeguard", "embed")
_VISION_KEYWORDS = ("llama-4", "scout", "maverick", "qwen3.8", "vision", "-vl")
_TEXT_PREFERENCE = (
    "llama-3.3-70b",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-maverick",
    "meta-llama/llama-4-scout",
    "qwen/qwen3.8",
    "qwen/qwen3",
    "openai/gpt-oss",
)


def _pick_available_model(client: OpenAI, need_vision: bool) -> str | None:
    try:
        models = [m.id for m in client.models.list().data if getattr(m, "id", None)]
    except Exception as exc:
        logger.warning("Could not list Groq models: %s", exc)
        return None

    chat_models = [
        m for m in models if not any(bad in m.lower() for bad in _NON_CHAT_KEYWORDS)
    ]
    if not chat_models:
        return None

    if need_vision:
        vision_candidates = [
            m for m in chat_models if any(vk in m.lower() for vk in _VISION_KEYWORDS)
        ]
        if vision_candidates:
            return vision_candidates[0]
        return None

    for pref in _TEXT_PREFERENCE:
        for m in chat_models:
            if pref in m.lower():
                return m
    return chat_models[0]


def _is_reasoning_model(model_name: str) -> bool:
    low = model_name.lower()
    return "gpt-oss" in low or "qwen3" in low


def _extract_content_or_raise(resp: Any) -> str:
    if not getattr(resp, "choices", None):
        return ""
    msg = resp.choices[0].message
    return (getattr(msg, "content", None) or "").strip()


def groq_chat_completion(
    *,
    messages: list[dict[str, Any]],
    temperature: float = 0.1,
    need_vision: bool = False,
    json_mode: bool = False,
    max_tokens: int | None = None,
    frequency_penalty: float | None = None,
) -> str:
    """Call Groq chat completions, handling reasoning models and auto-falling back on empty/404."""
    global _CACHED_TEXT_MODEL, _CACHED_VISION_MODEL
    settings = get_settings()

    client = OpenAI(
        api_key=settings.GROQ_API_KEY,
        base_url=settings.GROQ_BASE_URL,
    )

    preferred = (
        (_CACHED_VISION_MODEL or settings.GROQ_VISION_MODEL)
        if need_vision
        else (_CACHED_TEXT_MODEL or settings.GROQ_TEXT_MODEL)
    )

    kwargs: dict[str, Any] = {
        "model": preferred,
        "temperature": temperature,
        "messages": messages,
    }
    if max_tokens is not None:
        # Reasoning models spend max_tokens on thinking tokens first; avoid starving final output
        kwargs["max_tokens"] = max(max_tokens, 3500) if _is_reasoning_model(preferred) else max_tokens
    if frequency_penalty is not None:
        kwargs["frequency_penalty"] = frequency_penalty
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if _is_reasoning_model(preferred):
        kwargs["reasoning_effort"] = "medium"

    for attempt in range(3):
        try:
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception as param_exc:
                # Some providers/models reject reasoning_effort; retry cleanly without it
                if "reasoning_effort" in kwargs and "reasoning_effort" in str(param_exc).lower():
                    kwargs.pop("reasoning_effort", None)
                    resp = client.chat.completions.create(**kwargs)
                else:
                    raise

            content = _extract_content_or_raise(resp)
            if content:
                return content

            # Empty content (e.g. reasoning model exhausted token budget): fall back to non-reasoning model
            fallback = _pick_available_model(client, need_vision=need_vision)
            if fallback and fallback != kwargs["model"]:
                logger.warning(
                    "Groq model '%s' returned empty content; retrying with '%s'",
                    kwargs["model"],
                    fallback,
                )
                kwargs["model"] = fallback
                kwargs.pop("reasoning_effort", None)
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                resp2 = client.chat.completions.create(**kwargs)
                content2 = _extract_content_or_raise(resp2)
                if content2:
                    if not need_vision:
                        _CACHED_TEXT_MODEL = fallback
                    return content2
            raise RuntimeError(f"Groq model '{kwargs['model']}' returned empty response content")
        except RateLimitError:
            if attempt == 2:
                raise
            wait_s = 2.5 * (attempt + 1)
            logger.warning("Groq rate limit hit; retrying in %.1fs...", wait_s)
            time.sleep(wait_s)
        except NotFoundError:
            fallback = _pick_available_model(client, need_vision=need_vision)
            if not fallback or fallback == preferred:
                raise
            logger.warning(
                "Groq model '%s' not accessible; switching automatically to '%s'",
                preferred,
                fallback,
            )
            if need_vision:
                _CACHED_VISION_MODEL = fallback
            else:
                _CACHED_TEXT_MODEL = fallback

            kwargs["model"] = fallback
            kwargs.pop("reasoning_effort", None)
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                if json_mode:
                    kwargs.pop("response_format", None)
                    resp = client.chat.completions.create(**kwargs)
                else:
                    raise
            content = _extract_content_or_raise(resp)
            if content:
                return content
            raise RuntimeError(f"Groq fallback model '{fallback}' returned empty response content")
    raise RuntimeError("Groq completion failed after retries")

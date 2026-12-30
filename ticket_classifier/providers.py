"""
One classification schema, three LLM providers. This file is what lets
classify.py stay provider-agnostic — it builds a prompt once, then hands
it to whichever provider was selected, and gets the same normalized
{"queue":..., "priority":..., "type":..., "tags":[...]} dict back
regardless of which one answered.

WHY THIS FILE EXISTS AS ITS OWN MODULE
---------------------------------------
Each provider's structured-output mechanism is genuinely different:
  - Claude: output_config.format with a raw JSON schema dict.
  - OpenAI: client.responses.parse() with a Pydantic model (text_format).
  - Gemini: client.interactions.create() with response_format carrying
    a JSON schema (Pydantic's .model_json_schema() or a raw dict).
None of that difference should leak into classify.py, retrieval.py, or
eval.py — they just want "give me a prediction dict for this prompt."

All three API shapes below were verified against each provider's live
documentation (not memorized/guessed) before writing this — see the
conversation history for the fetch results. APIs like this drift, so if
a call here starts failing, re-check the provider's current docs before
assuming the taxonomy or prompt is at fault.
"""

from __future__ import annotations

from typing import Literal

import anthropic
from pydantic import BaseModel

from ticket_classifier import config

# --- Shared schema --------------------------------------------------------
# Two representations of the same taxonomy, because Claude and Gemini take
# a raw JSON Schema dict while OpenAI's responses.parse() wants a Pydantic
# model. Both are built from config.py's taxonomy lists — never hand-typed
# twice — so there is exactly one place that defines what a valid
# prediction looks like.

TICKET_SCHEMA = {
    "type": "object",
    "properties": {
        "queue": {"type": "string", "enum": config.QUEUES},
        "priority": {"type": "string", "enum": config.PRIORITIES},
        "type": {"type": "string", "enum": config.TYPES},
        # NOTE: minItems/maxItems are NOT supported by Claude's
        # structured-outputs schema validator ("complex array
        # constraints"). Discovered live: the first real API call 400'd
        # on this. The tag-count guidance lives in the prompt text
        # instead (classify.py's DEFAULT_STATIC_PROMPT) — the schema just
        # enforces "an array of strings." OpenAI/Gemini do support
        # minItems/maxItems, but we keep one schema shape for all three
        # rather than a stricter one for two providers and a looser one
        # for Claude — consistency here matters more than the extra
        # constraint.
        "tags": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["queue", "priority", "type", "tags"],
    "additionalProperties": False,
}


class TicketPrediction(BaseModel):
    """Pydantic mirror of TICKET_SCHEMA, for providers that want a model class instead of a raw dict."""

    queue: Literal[*config.QUEUES]
    priority: Literal[*config.PRIORITIES]
    type: Literal[*config.TYPES]
    tags: list[str]


# --- Client construction ---------------------------------------------------


def build_client(provider: str):
    """
    Construct a fresh client for one provider, reading its API key from
    the environment (same "key lives server-side only" rule as the rest
    of this project — see web.py's module docstring). Raises a clear,
    typed error naming the missing env var rather than letting the SDK's
    own (often cryptic) auth error surface first.
    """
    import os

    env_var = config.PROVIDER_ENV_VARS.get(provider)
    if env_var is None:
        raise ValueError(f"Unknown provider {provider!r}. Valid providers: {config.PROVIDERS}")
    if not os.environ.get(env_var):
        raise RuntimeError(f"{env_var} is not set — required to use the {provider!r} provider.")

    if provider == "claude":
        return anthropic.Anthropic()
    if provider == "openai":
        from openai import OpenAI

        return OpenAI()
    if provider == "gemini":
        from google import genai

        return genai.Client()
    raise ValueError(f"Unknown provider {provider!r}. Valid providers: {config.PROVIDERS}")


# --- Per-provider calls -----------------------------------------------------
# Each of these takes the fully-assembled prompt (already includes the
# static prompt + eval fixes + generated examples/ticket — see
# classify.py's build_prompt()) and returns a plain dict matching
# TICKET_SCHEMA. No provider-specific logic exists outside this file.


def _call_claude(prompt: str, client: anthropic.Anthropic, model: str) -> dict:
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": TICKET_SCHEMA}},
    )
    # output_config.format guarantees the first content block is text
    # containing valid JSON matching TICKET_SCHEMA — no regex needed.
    text = next(block.text for block in response.content if block.type == "text")
    import json

    return json.loads(text)


def _call_openai(prompt: str, client, model: str) -> dict:
    response = client.responses.parse(
        model=model,
        input=[{"role": "user", "content": prompt}],
        text_format=TicketPrediction,
    )
    return response.output_parsed.model_dump()


def _call_gemini(prompt: str, client, model: str) -> dict:
    interaction = client.interactions.create(
        model=model,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": TicketPrediction.model_json_schema(),
        },
    )
    return TicketPrediction.model_validate_json(interaction.output_text).model_dump()


_CALLERS = {
    "claude": _call_claude,
    "openai": _call_openai,
    "gemini": _call_gemini,
}


def call_llm(provider: str, prompt: str, client, model: str | None = None) -> dict:
    """
    Single entry point classify.py uses — dispatches to the right
    provider-specific function and always returns the same normalized
    shape: {"queue": ..., "priority": ..., "type": ..., "tags": [...]}.

    model selects which model within that provider answers (see
    config.PROVIDER_MODELS for the curated list per provider). None
    means "that provider's default" — config.PROVIDER_MODELS[provider][0].
    Not validated against the list here: providers occasionally add
    models faster than this file gets updated, and the provider's own
    API is the authority on whether a model id is valid, not a stale
    local list — an unrecognized id fails naturally as a 404/400 from
    the SDK, same as it would if you'd typed it by hand.
    """
    caller = _CALLERS.get(provider)
    if caller is None:
        raise ValueError(f"Unknown provider {provider!r}. Valid providers: {config.PROVIDERS}")
    resolved_model = model or config.PROVIDER_MODELS[provider][0]
    return caller(prompt, client, resolved_model)

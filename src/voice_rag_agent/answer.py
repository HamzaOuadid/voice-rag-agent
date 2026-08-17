"""Answer synthesis: turn retrieved passages into a spoken natural-language
answer, grounded in the knowledge base rather than model recall.

Two providers implement the same Protocol:

- TemplateFallbackProvider: deterministic, zero-dependency, no network call.
  This is the DEFAULT provider and what every test in this repo exercises,
  so the full voice loop is genuinely runnable end-to-end with no API key.
- AnthropicProvider: real API-backed synthesis for a more natural spoken
  answer, used automatically when ANTHROPIC_API_KEY is set in the
  environment. Never required -- if the key is absent, missing, or the
  `anthropic` package isn't installed, get_provider() silently falls back
  to the template provider instead of failing the call.

Both providers are handed the *same* retrieved passages, so grounding is
enforced by the retrieval step, not by the provider: the LLM path is asked
to answer using only the given passages and to say so if they're
insufficient, but the deterministic guarantee against fabrication comes
from the caller (pipeline.py) refusing to invoke either provider at all
when retrieval confidence is below threshold (see the no-match edge case).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

NO_MATCH_RESPONSE = (
    "I don't have information about that in our knowledge base. "
    "I don't want to guess, so let me connect you with a human agent who can help."
)


@dataclass
class Passage:
    chunk_id: int
    text: str
    title: str
    source_path: str


class AnswerProvider(Protocol):
    name: str

    def synthesize(self, question: str, passages: list[Passage]) -> str: ...


class TemplateFallbackProvider:
    """Deterministic answer synthesis: no LLM, no network call. Returns the
    top retrieved passage's text, optionally introduced with a one-line
    template, so the answer is always traceable verbatim to a specific
    knowledge-base source -- there is no way for this provider to fabricate
    content that isn't in the retrieved passages, since it never generates
    novel text."""

    name = "template-fallback"

    def synthesize(self, question: str, passages: list[Passage]) -> str:
        if not passages:
            return NO_MATCH_RESPONSE
        top = passages[0]
        return f"According to our {top.title} article: {top.text}"


class AnthropicProvider:
    """Real API-backed answer synthesis via the Anthropic Messages API.
    Only constructed when ANTHROPIC_API_KEY is present; raises at
    construction time otherwise so get_provider() can catch it and fall
    back cleanly."""

    name = "anthropic"

    def __init__(self, model: str = "claude-3-5-haiku-latest", api_key: str | None = None):
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        import anthropic  # optional dependency; only imported when a key is present

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def synthesize(self, question: str, passages: list[Passage]) -> str:
        if not passages:
            return NO_MATCH_RESPONSE
        context = "\n\n".join(f"[Source: {p.title}]\n{p.text}" for p in passages)
        prompt = (
            "You are a phone support agent. Answer the caller's question using ONLY the "
            "knowledge-base excerpts below. Keep the answer to 2-3 short sentences suitable "
            "for a spoken phone response. If the excerpts don't actually answer the question, "
            "say you don't have that information rather than guessing.\n\n"
            f"Knowledge base excerpts:\n{context}\n\n"
            f"Caller's question: {question}"
        )
        response = self._client.messages.create(
            model=self._model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if hasattr(block, "text")).strip()


def get_provider() -> AnswerProvider:
    """Return AnthropicProvider if a usable API key is configured, else the
    deterministic template fallback. Never raises."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicProvider()
        except Exception:
            pass
    return TemplateFallbackProvider()

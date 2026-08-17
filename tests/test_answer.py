"""Tests for answer synthesis: the deterministic template fallback (the
default provider, used by every other test in this suite since no API key
is configured in this environment) and the get_provider() selection logic."""

from __future__ import annotations

import pytest

from voice_rag_agent.answer import (
    NO_MATCH_RESPONSE,
    AnthropicProvider,
    Passage,
    TemplateFallbackProvider,
    get_provider,
)


def test_template_fallback_no_passages_is_honest_no_match():
    provider = TemplateFallbackProvider()
    response = provider.synthesize("What's the meaning of life?", [])
    assert response == NO_MATCH_RESPONSE


def test_template_fallback_grounds_answer_in_top_passage_verbatim():
    passage = Passage(chunk_id=1, text="Support is available 8am to 8pm ET.", title="Business Hours", source_path="business_hours.txt")
    provider = TemplateFallbackProvider()
    response = provider.synthesize("What are your hours?", [passage])
    # The passage text must appear verbatim -- this provider can never
    # fabricate content that isn't in the retrieved passage.
    assert passage.text in response
    assert "Business Hours" in response


def test_get_provider_without_api_key_returns_template_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = get_provider()
    assert isinstance(provider, TemplateFallbackProvider)
    assert provider.name == "template-fallback"


def test_anthropic_provider_requires_api_key():
    with pytest.raises(RuntimeError):
        AnthropicProvider(api_key=None)


def test_get_provider_falls_back_cleanly_on_bad_key(monkeypatch):
    # A key is present but the anthropic package may not even be installed
    # in this environment -- get_provider() must never raise either way.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-not-a-real-key")
    provider = get_provider()
    assert provider is not None

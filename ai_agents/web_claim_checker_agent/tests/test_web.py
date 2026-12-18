"""WebTools tests with a stub router (no network)."""

from types import SimpleNamespace

import pytest
from web_router import WebRouterError

from claim_checker.web import WebTools, build_router, focus_text


class StubRouter:
    def __init__(self, fail_providers=()):
        self.fail_providers = set(fail_providers)
        self.calls = []

    def search(self, query, provider=None, max_results=None, timeout=None):
        self.calls.append(("search", provider))
        if provider in self.fail_providers:
            raise WebRouterError(f"{provider} is down")
        result = SimpleNamespace(
            title="Eiffel Tower",
            url="https://example.org/eiffel",
            description="It is 330 m tall.",
            content="The tower is 330 metres tall.",
        )
        return SimpleNamespace(provider=provider or "auto-picked", results=[result])

    def extract(self, url, provider=None, timeout=None):
        self.calls.append(("extract", provider))
        if provider in self.fail_providers or "empty" in url:
            return SimpleNamespace(provider="jina", documents=[])
        doc = SimpleNamespace(content="Intro.\n\nThe tower opened on 31 March 1889.\n\nUnrelated footer.")
        return SimpleNamespace(provider=provider or "auto-picked", documents=[doc])


def test_search_records_backend_but_not_page_evidence():
    web = WebTools(StubRouter())
    results = web.search("eiffel height")
    assert results[0]["url"] == "https://example.org/eiffel"
    assert results[0]["snippet"] == "It is 330 m tall."
    assert web.pages == {}  # a snippet is not evidence until the page is read
    assert web.trace[0].backend == "auto-picked" and web.trace[0].ok


def test_pinned_backend_failure_falls_back_to_auto_routing():
    router = StubRouter(fail_providers={"exa-mcp"})
    web = WebTools(router, search_provider="exa-mcp")
    web.search("eiffel height")
    assert router.calls == [("search", "exa-mcp"), ("search", None)]
    assert [t.ok for t in web.trace] == [False, True]
    assert web.trace[1].note == "fallback after exa-mcp failed"


def test_read_without_text_is_an_error_in_the_trace():
    web = WebTools(StubRouter())
    with pytest.raises(WebRouterError):
        web.read("https://example.org/empty")
    assert web.trace[-1].ok is False


def test_read_keeps_relevant_paragraphs():
    web = WebTools(StubRouter(), page_chars=40)
    text = web.read("https://example.org/eiffel", focus="When did the tower open?")
    assert "1889" in text and "footer" not in text


def test_focus_text_returns_short_text_unchanged():
    assert focus_text("short", "anything", 100) == "short"


def test_build_router_ignores_environment_keys(monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "not-a-real-key")
    router = build_router()
    assert router is not None

"""Agent tests with a scripted model and a stub web layer (no network, no LLM)."""

import json
from types import SimpleNamespace

from claim_checker.agent import ClaimChecker, parse_json
from claim_checker.web import WebTools

PAGE = "The Eiffel Tower is 330 metres (1,083 ft) tall. It opened in 1889."


class StubRouter:
    def search(self, query, provider=None, max_results=None, timeout=None):
        hit = SimpleNamespace(
            title="Tower", url="https://example.org/t", description="Tower facts", content=""
        )
        return SimpleNamespace(provider="stub-search", results=[hit])

    def extract(self, url, provider=None, timeout=None):
        return SimpleNamespace(provider="stub-extract", documents=[SimpleNamespace(content=PAGE)])


def call(name, args, i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append((messages, tools))
        return self.replies.pop(0)


def checker(replies, **kw):
    return ClaimChecker(ScriptedModel(replies), WebTools(StubRouter()), **kw)


def test_extract_claims_reads_json_with_thinking_and_fences():
    reply = {"content": '<think>hmm</think>```json\n{"claims": ["A", "B", "C"]}\n```'}
    assert checker([reply], max_claims=2).extract_claims("text") == ["A", "B"]


def test_supported_verdict_with_verified_quote():
    replies = [
        {"content": "", "tool_calls": [call("search_web", {"query": "eiffel height"})]},
        {"content": "", "tool_calls": [call("read_page", {"url": "https://example.org/t"}, 1)]},
        {
            "content": "",
            "tool_calls": [
                call(
                    "submit_verdict",
                    {
                        "verdict": "supported",
                        "explanation": "Page gives 330 m.",
                        "quote": "The Eiffel Tower is 330 metres (1,083 ft) tall.",
                        "source_url": "https://example.org/t",
                    },
                    2,
                )
            ],
        },
    ]
    c = checker(replies)
    verdict = c.check_claim("The Eiffel Tower is 330 m tall.")
    assert verdict.verdict == "supported" and verdict.quote_verified and verdict.steps == 3
    assert [t.backend for t in c.web.trace] == ["stub-search", "stub-extract"]
    tool_messages = [m for m in c.model.seen[-1][0] if m["role"] == "tool"]
    assert "330 metres" in tool_messages[-1]["content"]


def test_invented_quote_is_downgraded():
    replies = [
        {"content": "", "tool_calls": [call("read_page", {"url": "https://example.org/t"})]},
        {
            "content": "",
            "tool_calls": [
                call(
                    "submit_verdict",
                    {
                        "verdict": "contradicted",
                        "explanation": "x",
                        "quote": "The tower is 500 metres tall.",
                        "source_url": "https://example.org/t",
                    },
                    1,
                )
            ],
        },
    ]
    verdict = checker(replies).check_claim("The tower is 330 m tall.")
    assert verdict.verdict == "not_enough_evidence"
    assert not verdict.quote_verified and "Downgraded" in verdict.explanation


def test_quote_from_a_page_never_read_is_not_accepted():
    replies = [
        {
            "content": "",
            "tool_calls": [
                call(
                    "submit_verdict",
                    {
                        "verdict": "supported",
                        "explanation": "x",
                        "quote": PAGE,
                        "source_url": "https://example.org/t",
                    },
                )
            ],
        }
    ]
    assert checker(replies).check_claim("claim").verdict == "not_enough_evidence"


def test_json_verdict_in_message_text_is_accepted():
    replies = [
        {"content": "", "tool_calls": [call("read_page", {"url": "https://example.org/t"})]},
        {
            "content": json.dumps(
                {
                    "verdict": "supported",
                    "explanation": "ok",
                    "quote": "It opened in 1889.",
                    "source_url": "https://example.org/t",
                }
            )
        },
    ]
    verdict = checker(replies).check_claim("It opened in 1889.")
    assert verdict.verdict == "supported" and verdict.quote_verified


def test_last_step_offers_only_submit_verdict():
    replies = [{"content": "", "tool_calls": [call("search_web", {"query": "q"}, i)]} for i in range(2)]
    replies.append({"content": "no idea"})
    c = checker(replies, max_steps=3)
    verdict = c.check_claim("claim")
    assert verdict.verdict == "not_enough_evidence"
    assert [t["function"]["name"] for t in c.model.seen[-1][1]] == ["submit_verdict"]


def test_web_errors_are_returned_to_the_model():
    class Failing(StubRouter):
        def extract(self, url, provider=None, timeout=None):
            return SimpleNamespace(provider="x", documents=[])

    replies = [
        {"content": "", "tool_calls": [call("read_page", {"url": "https://example.org/t"})]},
        {
            "content": "",
            "tool_calls": [
                call("submit_verdict", {"verdict": "not_enough_evidence", "explanation": "page failed"}, 1)
            ],
        },
    ]
    c = ClaimChecker(ScriptedModel(replies), WebTools(Failing()))
    assert c.check_claim("claim").verdict == "not_enough_evidence"
    tool_msg = [m for m in c.model.seen[-1][0] if m["role"] == "tool"][0]
    assert tool_msg["content"].startswith("Error:")


def test_check_text_counts():
    replies = [
        {"content": '{"claims": ["c1"]}'},
        {
            "content": "",
            "tool_calls": [call("submit_verdict", {"verdict": "not_enough_evidence", "explanation": "none"})],
        },
    ]
    report = checker(replies).check_text("text")
    assert report.counts() == {"supported": 0, "contradicted": 0, "not_enough_evidence": 1}


def test_parse_json_finds_object_in_prose():
    assert parse_json('Sure! {"verdict": "supported"} done') == {"verdict": "supported"}


def test_malformed_claims_field_gives_no_claims():
    assert checker([{"content": '{"claims": null}'}]).extract_claims("text") == []
    assert checker([{"content": '{"claims": "A claim"}'}]).extract_claims("text") == []
    assert checker([{"content": '{"claims": ["A", 3]}'}]).extract_claims("text") == []
    assert checker([{"content": '{"claims": ["A", " "]}'}]).extract_claims("text") == ["A"]


def test_quote_seen_only_in_a_search_snippet_is_downgraded():
    class SnippetRouter(StubRouter):
        def search(self, query, provider=None, max_results=None, timeout=None):
            hit = SimpleNamespace(title="Tower", url="https://example.org/t", description=PAGE, content=PAGE)
            return SimpleNamespace(provider="stub-search", results=[hit])

    replies = [
        {"content": "", "tool_calls": [call("search_web", {"query": "eiffel height"})]},
        {
            "content": "",
            "tool_calls": [
                call(
                    "submit_verdict",
                    {
                        "verdict": "supported",
                        "explanation": "snippet says so",
                        "quote": "The Eiffel Tower is 330 metres (1,083 ft) tall.",
                        "source_url": "https://example.org/t",
                    },
                    1,
                )
            ],
        },
    ]
    c = ClaimChecker(ScriptedModel(replies), WebTools(SnippetRouter()))
    verdict = c.check_claim("The Eiffel Tower is 330 metres tall.")
    assert verdict.verdict == "not_enough_evidence" and not verdict.quote_verified


def test_quote_joined_across_two_reads_of_a_page_is_downgraded():
    c = checker([])
    c.web.pages["https://example.org/t"] = [
        "The tower is 300 metres tall.",
        "Including antennas it is 330 metres tall.",
    ]
    joined = c._make_verdict(
        "claim",
        {
            "verdict": "supported",
            "explanation": "x",
            "quote": "The tower is 300 metres tall. Including antennas it is 330 metres tall.",
            "source_url": "https://example.org/t",
        },
    )
    single = c._make_verdict(
        "claim",
        {
            "verdict": "supported",
            "explanation": "x",
            "quote": "Including antennas it is 330 metres tall.",
            "source_url": "https://example.org/t",
        },
    )
    assert joined.verdict == "not_enough_evidence" and not joined.quote_verified
    assert single.verdict == "supported" and single.quote_verified

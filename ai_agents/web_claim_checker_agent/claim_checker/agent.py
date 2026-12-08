"""The claim-checking agent.

Step 1 asks the model to split the input into short, checkable claims.
Step 2 runs a small tool-calling loop per claim: the model searches, reads
pages and finally calls ``submit_verdict`` with a quote from a page it read.
The quote is checked against the fetched text before the verdict is accepted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from web_router import WebRouterError

from .web import WebTools

VERDICTS = ("supported", "contradicted", "not_enough_evidence")

CLAIMS_PROMPT = """You split text into factual claims that can be checked on the web.
Rules:
- One claim per item, short and self-contained (repeat the subject instead of "it").
- Keep only facts: numbers, dates, names, events, records. Skip opinions and advice.
- At most {max_claims} claims, the most important first.
Reply with JSON only, in this shape: {{"claims": ["...", "..."]}}"""

CHECK_PROMPT = """You are a careful fact checker. Check ONE claim against web sources.
1. Call search_web with a short query.
2. Call read_page on the one or two most promising results.
3. Call submit_verdict once you have evidence, or when the sources do not settle it.

Verdicts: "supported", "contradicted" or "not_enough_evidence".
The quote must be copied word for word from a page you read with read_page,
and source_url must be that page's URL. Search snippets are not enough. Never invent a quote."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web. Returns titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read a web page and return the text most related to the claim.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_verdict",
            "description": "Give the final verdict for the claim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "explanation": {"type": "string"},
                    "quote": {"type": "string"},
                    "source_url": {"type": "string"},
                },
                "required": ["verdict", "explanation"],
            },
        },
    },
]


class ChatModel(Protocol):
    """Anything that can answer a chat request, optionally with tool calls."""

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Return an assistant message dict: ``content`` and optional ``tool_calls``."""


@dataclass
class Verdict:
    claim: str
    verdict: str
    explanation: str
    quote: str = ""
    source_url: str = ""
    quote_verified: bool = False
    steps: int = 0


@dataclass
class Report:
    text: str
    verdicts: list[Verdict] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {v: sum(1 for item in self.verdicts if item.verdict == v) for v in VERDICTS}


def parse_json(text: str) -> Any:
    """Read JSON from a model reply that may contain code fences or thinking text."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[*_`#>\[\]]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class ClaimChecker:
    def __init__(self, model: ChatModel, web: WebTools, *, max_claims: int = 5, max_steps: int = 6) -> None:
        self.model = model
        self.web = web
        self.max_claims = max_claims
        self.max_steps = max_steps

    def extract_claims(self, text: str) -> list[str]:
        reply = self.model.chat(
            [
                {"role": "system", "content": CLAIMS_PROMPT.format(max_claims=self.max_claims)},
                {"role": "user", "content": text},
            ]
        )
        try:
            claims = parse_json(reply.get("content") or "").get("claims", [])
        except (json.JSONDecodeError, AttributeError):
            claims = []
        if not isinstance(claims, list) or not all(isinstance(c, str) for c in claims):
            claims = []  # malformed reply: treat as no claims
        return [c.strip() for c in claims if c.strip()][: self.max_claims]

    def check_claim(self, claim: str) -> Verdict:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CHECK_PROMPT},
            {"role": "user", "content": f"Claim: {claim}"},
        ]
        for step in range(1, self.max_steps + 1):
            # On the last step only the verdict tool is offered, so the loop ends.
            tools = TOOLS if step < self.max_steps else TOOLS[2:]
            reply = self.model.chat(messages, tools=tools)
            calls = reply.get("tool_calls") or []
            if not calls:
                verdict = self._verdict_from_text(claim, reply.get("content") or "")
                if verdict:
                    verdict.steps = step
                    return verdict
                messages.append({"role": "assistant", "content": reply.get("content") or ""})
                messages.append({"role": "user", "content": "Use the tools, then call submit_verdict."})
                continue
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                args = _arguments(call["function"].get("arguments"))
                if name == "submit_verdict":
                    verdict = self._make_verdict(claim, args)
                    verdict.steps = step
                    return verdict
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": self._run_tool(name, args, claim)}
                )
        return Verdict(
            claim,
            "not_enough_evidence",
            "The agent ran out of steps before reaching a verdict.",
            steps=self.max_steps,
        )

    def check_text(self, text: str, on_claim=None) -> Report:
        report = Report(text)
        for claim in self.extract_claims(text):
            verdict = self.check_claim(claim)
            report.verdicts.append(verdict)
            if on_claim:
                on_claim(verdict)
        return report

    def _run_tool(self, name: str, args: dict[str, Any], claim: str) -> str:
        try:
            if name == "search_web":
                return json.dumps(self.web.search(str(args.get("query") or claim)), ensure_ascii=False)
            if name == "read_page":
                return self.web.read(str(args.get("url", "")), focus=claim)
        except WebRouterError as exc:
            return f"Error: {exc}"
        return f"Error: unknown tool {name}"

    def _verdict_from_text(self, claim: str, content: str) -> Verdict | None:
        """Some local models answer with JSON in the message instead of a tool call."""
        try:
            data = parse_json(content)
        except (json.JSONDecodeError, TypeError):
            return None
        if isinstance(data, dict) and data.get("verdict") in VERDICTS:
            return self._make_verdict(claim, data)
        return None

    def _make_verdict(self, claim: str, args: dict[str, Any]) -> Verdict:
        verdict = str(args.get("verdict", "not_enough_evidence"))
        if verdict not in VERDICTS:
            verdict = "not_enough_evidence"
        quote = str(args.get("quote") or "").strip().strip('"')
        url = str(args.get("source_url") or "").strip()
        explanation = str(args.get("explanation") or "").strip()
        verified = bool(quote) and self._quote_found(quote, url)
        if verdict != "not_enough_evidence" and not verified:
            explanation = (
                f"{explanation} (Downgraded: the quote was not found in the fetched source text.)"
            ).strip()
            verdict = "not_enough_evidence"
        return Verdict(claim, verdict, explanation, quote, url, verified)

    def _quote_found(self, quote: str, url: str) -> bool:
        needle = normalize(quote)
        if len(needle) < 12:
            return False
        sources = self.web.pages.get(url, [])
        return any(needle in normalize(text) for text in sources)


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}

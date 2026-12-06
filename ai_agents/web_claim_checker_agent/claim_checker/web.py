"""Web tools for the agent: keyless search and page reading through WebRouter.

WebRouter sends each call to one of several web backends. With no API keys it
uses its free keyless backends. Every call is recorded in ``trace`` so the
report can show which backend answered and when a fallback happened.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from web_router import WebRouter, WebRouterError


@dataclass
class TraceEntry:
    """One web call made while checking claims."""

    tool: str  # "search" or "read"
    target: str  # the query or the URL
    backend: str  # backend that answered, or "-" when every backend failed
    seconds: float
    ok: bool
    note: str = ""


def build_router() -> WebRouter:
    """A router that only uses keyless backends.

    ``use_environment=False`` stops WebRouter from picking up provider API keys
    that happen to be set in the shell, so a run never uses a paid account by
    accident.
    """
    return WebRouter(use_environment=False)


def focus_text(text: str, query: str, limit: int) -> str:
    """Keep the paragraphs that share the most words with ``query``.

    Pages are often far longer than a small local model can read. Picking the
    relevant paragraphs (kept in page order) fits the evidence into ``limit``
    characters.
    """
    if len(text) <= limit:
        return text
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#)", text) if p.strip()]
    scored = sorted(
        range(len(paragraphs)),
        key=lambda i: -len(words & set(re.findall(r"[a-z0-9]+", paragraphs[i].lower()))),
    )
    keep: set[int] = set()
    size = 0
    for i in scored:
        if size + len(paragraphs[i]) > limit:
            continue
        keep.add(i)
        size += len(paragraphs[i]) + 2
    if not keep:
        return text[:limit]
    return "\n\n".join(paragraphs[i] for i in sorted(keep))


class WebTools:
    """Search and read pages, remembering every page text the agent has seen."""

    def __init__(
        self,
        router: Any | None = None,
        *,
        search_provider: str | None = None,
        extract_provider: str | None = None,
        max_results: int = 5,
        timeout: float = 45.0,
        page_chars: int = 6000,
    ) -> None:
        self.router = router if router is not None else build_router()
        self.search_provider = search_provider or None
        self.extract_provider = extract_provider or None
        self.max_results = max_results
        self.timeout = timeout
        self.page_chars = page_chars
        self.trace: list[TraceEntry] = []
        # Full text seen per URL (search result text and extracted pages).
        # Quotes in verdicts are checked against this.
        self.seen: dict[str, str] = {}

    def _call(self, tool: str, target: str, pinned: str | None, run) -> Any:
        """Run one web call. If a pinned backend fails, retry with automatic routing."""
        start = time.monotonic()
        try:
            response = run(pinned)
            self.trace.append(
                TraceEntry(tool, target, response.provider, round(time.monotonic() - start, 1), True)
            )
            return response
        except WebRouterError as exc:
            if pinned is None:
                self.trace.append(
                    TraceEntry(tool, target, "-", round(time.monotonic() - start, 1), False, _short(exc))
                )
                raise
            self.trace.append(
                TraceEntry(tool, target, pinned, round(time.monotonic() - start, 1), False, _short(exc))
            )
        start = time.monotonic()
        try:
            response = run(None)
        except WebRouterError as exc:
            self.trace.append(
                TraceEntry(tool, target, "-", round(time.monotonic() - start, 1), False, _short(exc))
            )
            raise
        self.trace.append(
            TraceEntry(
                tool,
                target,
                response.provider,
                round(time.monotonic() - start, 1),
                True,
                f"fallback after {pinned} failed",
            )
        )
        return response

    def search(self, query: str) -> list[dict[str, str]]:
        """Search the web. Returns title, URL and a short snippet per result."""
        response = self._call(
            "search",
            query,
            self.search_provider,
            lambda provider: self.router.search(
                query, provider=provider, max_results=self.max_results, timeout=self.timeout
            ),
        )
        results = []
        for item in response.results[: self.max_results]:
            text = item.content or item.description or ""
            if text:
                self.seen[item.url] = self.seen.get(item.url, "") + "\n" + text
            results.append(
                {
                    "title": item.title or "",
                    "url": item.url,
                    "snippet": (item.description or item.content or "")[:300],
                }
            )
        return results

    def read(self, url: str, focus: str = "") -> str:
        """Fetch a page as text, trimmed to the paragraphs most related to ``focus``."""

        def run(provider: str | None) -> Any:
            response = self.router.extract(url, provider=provider, timeout=self.timeout)
            if not response.documents or not response.documents[0].content:
                raise WebRouterError(f"no text extracted from {url}")
            return response

        response = self._call("read", url, self.extract_provider, run)
        text = response.documents[0].content
        self.seen[url] = self.seen.get(url, "") + "\n" + text
        return focus_text(text, focus, self.page_chars)


def _short(exc: Exception) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return message[:160]

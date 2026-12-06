"""Keyless web claim checker: a tool-calling agent that checks claims with WebRouter."""

from .agent import VERDICTS, ClaimChecker, Report, Verdict
from .llm import OpenAICompatibleModel
from .web import TraceEntry, WebTools, build_router

__all__ = [
    "VERDICTS",
    "ClaimChecker",
    "OpenAICompatibleModel",
    "Report",
    "TraceEntry",
    "Verdict",
    "WebTools",
    "build_router",
]

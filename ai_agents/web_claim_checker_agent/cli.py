"""Check the claims in a piece of text from the command line.

python cli.py "The Eiffel Tower is 330 metres tall and opened in 1889."
python cli.py --file draft.txt --search-provider exa-mcp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from dotenv import load_dotenv
from openai import APIConnectionError

from claim_checker import ClaimChecker, OpenAICompatibleModel, WebTools

ICONS = {
    "supported": "SUPPORTED",
    "contradicted": "CONTRADICTED",
    "not_enough_evidence": "NOT ENOUGH EVIDENCE",
}


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Check the factual claims in a text against the web.")
    parser.add_argument("text", nargs="?", help="Text to check (or use --file)")
    parser.add_argument("--file", help="Read the text from this file")
    parser.add_argument("--max-claims", type=int, default=int(os.getenv("MAX_CLAIMS", "5")))
    parser.add_argument(
        "--search-provider",
        default=os.getenv("WEB_SEARCH_PROVIDER"),
        help="Pin a search backend, e.g. exa-mcp",
    )
    parser.add_argument(
        "--extract-provider",
        default=os.getenv("WEB_EXTRACT_PROVIDER"),
        help="Pin an extract backend, e.g. jina",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = args.text or ""
    if not text.strip():
        parser.error("give some text or --file")

    web = WebTools(search_provider=args.search_provider, extract_provider=args.extract_provider)
    model = OpenAICompatibleModel()
    checker = ClaimChecker(model, web, max_claims=args.max_claims)

    def progress(verdict):
        if not args.json:
            print(f"- [{ICONS[verdict.verdict]}] {verdict.claim}", file=sys.stderr, flush=True)

    try:
        report = checker.check_text(text, on_claim=progress)
    except APIConnectionError:
        print(
            f"Could not reach the model at {model.base_url}. Start Ollama and pull the model "
            f"(ollama pull {model.model}), or set LLM_BASE_URL and LLM_MODEL in .env.",
            file=sys.stderr,
        )
        return 1

    if args.json:
        print(
            json.dumps(
                {"verdicts": [asdict(v) for v in report.verdicts], "trace": [asdict(t) for t in web.trace]},
                indent=2,
            )
        )
        return 0

    print()
    for i, v in enumerate(report.verdicts, 1):
        print(f"{i}. {v.claim}\n   Verdict: {ICONS[v.verdict]}\n   Why: {v.explanation}")
        if v.quote:
            print(f'   Quote: "{v.quote}"' + (" (found in source)" if v.quote_verified else ""))
        if v.source_url:
            print(f"   Source: {v.source_url}")
        print()
    counts = report.counts()
    print(", ".join(f"{n} {ICONS[k].lower()}" for k, n in counts.items()))
    print("\nWeb calls:")
    for t in web.trace:
        status = "ok" if t.ok else "failed"
        note = f" ({t.note})" if t.note else ""
        print(f"  {t.tool:<6} {t.backend:<14} {t.seconds:>5.1f}s {status}{note}  {t.target[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

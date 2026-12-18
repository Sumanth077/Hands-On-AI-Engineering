"""Floo Sandbox Code Agent: run agent-generated Python code in an isolated Floo Sandbox.

The pattern this project teaches is the one code agents need most: never run
model-written code on your own machine. The code is written into a Floo
Sandbox with the ``floo-sandbox`` SDK, executed there, and only its stdout,
stderr, and exit code come back. The sandbox is terminated afterwards.

No LLM key is needed: pick a built-in example task (the kind of snippet an
agent would generate), pass your own with ``--code``, or pass a file with
``--file``. Swap the example snippets for output from your favourite agent
framework (smolagents, LangGraph, CrewAI, ...) and the sandbox step is the
same.

Requires ``FLOO_API_KEY`` (and ``FLOO_ORG_ID`` for a personal key that
belongs to more than one org). See README.md.
"""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Built-in example tasks: short, self-contained snippets of the sort an agent
# generates, each printing a checkable result.
EXAMPLE_TASKS = {
    "csv_stats": (
        "import csv, io, statistics\n"
        "rows = list(csv.DictReader(io.StringIO('name,score\\na,10\\nb,20\\nc,30\\n')))\n"
        "scores = [int(r['score']) for r in rows]\n"
        "print({'mean': statistics.mean(scores), 'median': statistics.median(scores)})\n"
    ),
    "fibonacci": (
        "def fib(n):\n"
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n"
        "print([fib(i) for i in range(10)])\n"
    ),
}


def run_in_floo_sandbox(code: str, timeout: int = 600) -> tuple[str, str, int]:
    """Write ``code`` into a fresh Floo Sandbox, run it, and return its output.

    Returns ``(stdout, stderr, returncode)``. The sandbox is always
    terminated, even when the code raises or times out.
    """
    # Imported here so `--help` and `--list` work without the SDK installed
    # or a key configured.
    import floo_sandbox as modal

    if not os.getenv("FLOO_API_KEY"):
        raise SystemExit(
            "FLOO_API_KEY is not set. Copy .env.example to .env and add your "
            "Floo API key (see README.md)."
        )

    app = modal.App.lookup("floo-sandbox-code-agent", create_if_missing=True)
    sandbox = modal.Sandbox.create(
        app=app,
        image=modal.Image.debian_slim(),
        timeout=timeout,
    )
    try:
        sandbox.filesystem.write_text(code, "/tmp/agent_code.py")
        process = sandbox.exec("python3", "/tmp/agent_code.py")
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        returncode = process.wait()
        return stdout, stderr, returncode
    finally:
        sandbox.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--task",
        choices=sorted(EXAMPLE_TASKS),
        default="csv_stats",
        help="Built-in example task to run (default: csv_stats)",
    )
    group.add_argument("--code", help="Python code to run, as a string")
    group.add_argument("--file", help="Path to a Python file to run")
    parser.add_argument(
        "--list", action="store_true", help="List the built-in example tasks and exit"
    )
    args = parser.parse_args()

    if args.list:
        for name in sorted(EXAMPLE_TASKS):
            print(name)
        return 0

    if args.code:
        code = args.code
    elif args.file:
        with open(args.file, encoding="utf-8") as fh:
            code = fh.read()
    else:
        code = EXAMPLE_TASKS[args.task]

    print("Running in a Floo Sandbox (not on this machine)...\n")
    print("--- code ---")
    print(code)
    stdout, stderr, returncode = run_in_floo_sandbox(code)
    print("--- stdout ---")
    print(stdout, end="")
    if stderr:
        print("--- stderr ---")
        print(stderr, end="", file=sys.stderr)
    print(f"--- exit code: {returncode} ---")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())

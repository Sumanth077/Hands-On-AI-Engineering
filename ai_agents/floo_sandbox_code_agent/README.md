# Floo Sandbox Code Agent

> Run agent-generated Python code safely: the code executes in an isolated Floo Sandbox, never on your own machine, and only its output comes back.

## Overview

Code agents write code that has to run somewhere. Running it locally is the risky default: a generated snippet can read files, open sockets, or loop forever. Floo Sandbox Code Agent shows the safe pattern in one small file. It takes a snippet (a built-in example task, `--code`, or `--file`), writes it into a fresh [Floo](https://getfloo.com) Sandbox using the `floo-sandbox` Python SDK, runs it there with `sandbox.exec`, prints stdout, stderr, and the exit code, and terminates the sandbox.

Floo runs isolated code-execution sandboxes through its API: a sandbox's files live in a workspace, a micro-VM attaches only while a command runs, and the sandbox keeps its files, env, and id between machines. The SDK mirrors Modal's `Sandbox` API, so the calls here (`App.lookup`, `Sandbox.create`, `filesystem.write_text`, `exec`, `terminate`) will look familiar if you have used Modal.

No LLM key is needed. The built-in tasks stand in for agent output; feed in code from smolagents, LangGraph, CrewAI, or any other framework and the sandbox step is unchanged.

## Features

- **Isolated execution**: generated code runs in a Floo Sandbox, not on your machine
- **Three ways in**: built-in example tasks, `--code "..."`, or `--file snippet.py`
- **Full result back**: stdout, stderr, and the real exit code (the CLI exits with it)
- **Always cleaned up**: the sandbox is terminated in a `finally` block, even on errors
- **Time-boxed**: sandboxes are created with a 600 second timeout by default

## Tech Stack

| Layer | Technology |
|---|---|
| Sandbox | [Floo](https://getfloo.com) via the [`floo-sandbox`](https://pypi.org/project/floo-sandbox/) Python SDK |
| Image | `Image.debian_slim()` (Debian with Python) |
| Environment | python-dotenv |
| UI | Command line (`argparse`) |

## Prerequisites

- Python 3.10 or later
- A Floo API key, from your account at [getfloo.com](https://getfloo.com)

## Installation

**Clone the repository**

```bash
git clone https://github.com/Sumanth077/Hands-On-AI-Engineering.git
cd Hands-On-AI-Engineering/ai_agents/floo_sandbox_code_agent
```

**Create and activate a virtual environment**

*Windows*
```bash
python -m venv .venv
.venv\Scripts\activate
```

*macOS / Linux*
```bash
python -m venv .venv
source .venv/bin/activate
```

**Install dependencies**

```bash
pip install -r requirements.txt
```

**Set up environment variables**

```bash
cp .env.example .env
```

Open `.env` and paste your Floo API key (see [Environment Variables](#environment-variables)).

## Usage

Run a built-in example task:

```bash
python app.py --task csv_stats
python app.py --task fibonacci
python app.py --list
```

Run your own (or your agent's) code:

```bash
python app.py --code "print(sum(range(101)))"
python app.py --file snippet.py
```

**Example output**

```text
Running in a Floo Sandbox (not on this machine)...

--- code ---
...
--- stdout ---
{'mean': 20.0, 'median': 20}
--- exit code: 0 ---
```

## How It Works

1. `modal.App.lookup("floo-sandbox-code-agent", create_if_missing=True)` gets the Floo app the sandboxes belong to.
2. `modal.Sandbox.create(app=app, image=modal.Image.debian_slim(), timeout=600)` creates an isolated sandbox.
3. `sandbox.filesystem.write_text(code, "/tmp/agent_code.py")` writes the snippet into the sandbox workspace; no machine boots for file operations.
4. `sandbox.exec("python3", "/tmp/agent_code.py")` runs it on an attached micro-VM; `process.stdout.read()`, `process.stderr.read()`, and `process.wait()` return the output and exit code.
5. `sandbox.terminate()` ends the sandbox, in a `finally` block so it always runs.

## Environment Variables

| Variable | Description | Where to get it |
|---|---|---|
| `FLOO_API_KEY` | Authenticates the `floo-sandbox` SDK with Floo | Your Floo account settings |
| `FLOO_ORG_ID` | Optional. Names the org sandboxes are created in; needed only for a personal key that belongs to more than one org | Your Floo account settings |

`.env.example`:

```env
FLOO_API_KEY=your_floo_api_key_here
# FLOO_ORG_ID=your_floo_org_id_here
```

## Project Structure

```text
floo_sandbox_code_agent/
├── app.py            # CLI, example tasks, and run_in_floo_sandbox()
├── requirements.txt  # Python dependencies
├── .env              # Your secrets (git-ignored)
└── .env.example      # Template for .env
```

[Back to Top](#floo-sandbox-code-agent)

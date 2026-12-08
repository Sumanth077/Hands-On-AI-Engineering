# Web Claim Checker Agent

> Paste a paragraph and a tool-calling agent checks each factual claim against live web sources, with quotes, links and no API keys.

## Overview

Checking a draft by hand means one search and a few open tabs per claim, and LLM output often mixes correct statements with made-up ones. This agent does that work for you:

1. A local model splits the text into short, checkable claims and skips opinions.
2. For each claim, the model runs a small tool loop: `search_web`, then `read_page` on the best results, then `submit_verdict`.
3. Every verdict (supported, contradicted or not enough evidence) comes with a quote and the URL it came from. The app checks that the quote really appears in a page the agent read with `read_page` (a search snippet alone does not count); if it does not, the verdict is downgraded to **not enough evidence**.

The web layer is [WebRouter](https://github.com/Nimbleway/webrouter), an open-source Python library that sends each search or page read to one of several web backends. With no API keys it uses its free keyless backends, so the whole project runs with no account and no key: a local model through [Ollama](https://ollama.com/) and keyless web access through WebRouter. A trace shows which backend answered each call, and when a pinned backend fails the agent retries with WebRouter's automatic routing.

It is useful for anyone who publishes or reviews text: checking a blog draft, a press release, a chatbot answer or a homework essay before it goes out.

## Features

- **Claim extraction**: turns a paragraph into atomic claims, most important first.
- **Tool-calling agent loop**: the model decides what to search and which pages to read, with a step limit.
- **Grounded verdicts**: each verdict needs a quote found in a page the agent actually fetched.
- **No API keys**: Ollama for the model, WebRouter's keyless backends for search and page extraction.
- **Multi-backend web access**: pin a backend (for example `exa-mcp`) or let WebRouter choose; failures fall back automatically and show up in the trace.
- **Streamlit UI and CLI**, plus offline tests with stubbed web and model calls.

## Tech Stack

**Frameworks & Libraries:**
- [WebRouter](https://github.com/Nimbleway/webrouter) (`webrouter` on PyPI) for web search and page extraction ([documentation](https://docs.webrouter.net/))
- [OpenAI Python SDK](https://github.com/openai/openai-python) as the client for Ollama's OpenAI-compatible API (tool calling)
- python-dotenv, pytest

**Additional Tools:**
- Web Framework: Streamlit
- Model: Ollama with a local tool-calling model (default `qwen3.5:9b`), or any OpenAI-compatible server

## Prerequisites

- Python 3.11 or higher
- [Ollama](https://ollama.com/download) running locally with a model that supports tool calling:
  ```bash
  ollama pull qwen3.5:9b
  ```
  On Apple silicon you can also use `qwen3.5:9b-mxfp8`, an MLX build of the same model; set `LLM_MODEL` to its name.
- No API keys. To use a hosted model instead, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for any OpenAI-compatible server.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Sumanth077/Hands-On-AI-Engineering.git
cd Hands-On-AI-Engineering/ai_agents/web_claim_checker_agent
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables (optional)

The defaults work as they are. Copy the example file only if you want to change the model or pin a web backend:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint (Ollama by default) |
| `LLM_MODEL` | `qwen3.5:9b` | Model name; it must support tool calling |
| `LLM_API_KEY` | unset | Only for hosted servers; Ollama ignores it |
| `WEB_SEARCH_PROVIDER` | unset | Pin a search backend, for example `exa-mcp`, `parallel-mcp` or `you-mcp` |
| `WEB_EXTRACT_PROVIDER` | unset | Pin a page extraction backend, for example `jina` |
| `MAX_CLAIMS` | `5` | Maximum claims checked per run |

The router is built with `WebRouter(use_environment=False)`, so web provider API keys that happen to be set in your shell are ignored and a run never uses a paid account by accident.

## Usage

### Running the Application

```bash
# Streamlit UI
streamlit run app.py

# Command line
python cli.py "The Eiffel Tower was completed in 1889 and is about 330 metres tall."
python cli.py --file draft.txt
python cli.py --search-provider exa-mcp "Mount Everest is 8,849 metres high."
python cli.py --json "..."   # machine-readable report with the web call trace
```

### Example Usage

**Input:**
```
The Eiffel Tower was completed in 1889 for the World's Fair in Paris.
It is about 330 metres tall and was the tallest structure in the world until 1950.
```

**Output** (a real run with `LLM_MODEL=qwen3.5:9b-mxfp8` and no API keys):
```
1. The Eiffel Tower was completed in 1889.
   Verdict: NOT ENOUGH EVIDENCE
   Why: The official Eiffel Tower website states that the tower was built for the 1889 Exposition Universelle and lists "Date of construction of the Eiffel Tower" as 1889. It also mentions it opened in 1889. (Downgraded: the quote was not found in the fetched source text.)
   Quote: "The Eiffel Tower was built by Gustave Eiffel for the 1889 Exposition Universelle... Date of construction of the Eiffel Tower 1 889"
   Source: https://www.toureiffel.paris/en/the-monument/key-figures

2. The Eiffel Tower was built for the World's Fair in Paris.
   Verdict: SUPPORTED
   Why: Multiple sources confirm that the Eiffel Tower was built for the 1889 World's Fair (Exposition Universelle) in Paris. The official website of the Eiffel Tower states: "The Eiffel Tower was built to be one the main attractions at the Paris World's Fair in 1889." Another source notes it was built as part of preparations for the fair and opened to the public on May 6, 1889, during the six-month Fair.
   Quote: "The Eiffel Tower was built to be one the main attractions at the Paris World's Fair in 1889." (found in source)
   Source: https://www.toureiffel.paris/en/news/history-and-culture/15-essential-things-know-about-eiffel-tower

3. The Eiffel Tower is about 330 metres tall.
   Verdict: SUPPORTED
   Why: The source explicitly states that the Eiffel Tower is 330 m (1,083 ft) tall. It notes this figure includes the antennas added in March 2022, which brought the height to 330 meters from a previous 324 meters. The iron structure itself is about 300 meters, but the total height including equipment is widely cited as 330 meters.
   Quote: "The Eiffel Tower is 330 m (1,083 ft) tall." (found in source)
   Source: https://heightcomparison3d.com/landmarks/eiffel-tower

4. The Eiffel Tower was the tallest structure in the world until 1950.
   Verdict: CONTRADICTED
   Why: The Britannica article states that "The Eiffel Tower was the tallest structure in the world until the topping off of the Chrysler Building in New York City in 1929." This contradicts the claim that it remained the tallest until 1950. The Chrysler Building surpassed it in 1930, and the Empire State Building later in 1931.
   Quote: "The Eiffel Tower was the tallest structure in the world until the topping off of the Chrysler Building in New York City in 1929." (found in source)
   Source: https://www.britannica.com/topic/Eiffel-Tower-Paris-France

2 supported, 1 contradicted, 1 not enough evidence

Web calls:
  search nimble           1.7s ok  Eiffel Tower completed 1889
  read   tavily          23.2s ok  https://www.toureiffel.paris/en/the-monument/key-figures
  search nimble           1.4s ok  Eiffel Tower built for World's Fair Paris
  read   tavily          23.1s ok  https://eiffeltowertravel.com/history
  read   nimble           1.9s ok  https://www.toureiffel.paris/en/news/history-and-culture/15-essential-
  search nimble           1.2s ok  Eiffel Tower height meters
  read   tavily          23.0s ok  https://heightcomparison3d.com/landmarks/eiffel-tower
  search nimble           1.3s ok  Eiffel Tower tallest structure in world until 1950
  read   nimble           3.5s ok  https://www.britannica.com/topic/Eiffel-Tower-Paris-France
```

The first verdict shows the quote check at work: the model stitched two parts of the page together with "...", the joined quote does not appear in the fetched text, so the verdict was downgraded to not enough evidence. The 1950 claim is caught as wrong. The web call trace shows WebRouter's automatic routing at work, with page reads split between two keyless backends.

## How It Works

```
text ──► extract claims (LLM) ──► for each claim:
                                    ┌──────────────────────────────────────┐
                                    │ LLM ─► search_web ─► WebRouter.search │
                                    │  ▲  ─► read_page  ─► WebRouter.extract│
                                    │  └──── results / page text ◄──────────┤
                                    │ LLM ─► submit_verdict(quote, url)     │
                                    └──────────────────────────────────────┘
                                    quote found in fetched text? keep verdict
                                    otherwise ─► not enough evidence
```

- `claim_checker/web.py` wraps WebRouter. `search` and `read` record a trace entry per call (backend, seconds, success). If a pinned backend fails, the call is retried once with automatic routing. Long pages are trimmed to the paragraphs that share the most words with the claim, so small local models get the relevant evidence.
- `claim_checker/agent.py` holds the prompts, tool schemas and the loop. On the last step only `submit_verdict` is offered, so every claim ends with a verdict. Models that reply with a JSON verdict in plain text instead of a tool call are handled too.
- `claim_checker/llm.py` is a thin OpenAI-compatible client, so switching from Ollama to another server is configuration only.

## Project Structure

```
web_claim_checker_agent/
├── app.py                  # Streamlit UI
├── cli.py                  # Command-line interface
├── claim_checker/
│   ├── __init__.py
│   ├── agent.py            # Claim extraction, tool loop, quote check
│   ├── llm.py              # Ollama / OpenAI-compatible chat client
│   └── web.py              # WebRouter search and extract tools with a call trace
├── tests/                  # Offline tests (stubbed web and model)
├── requirements.txt
├── .env.example
└── README.md
```

## Testing

The tests use a stub router and a scripted model, so they need no network, model or keys:

```bash
python -m pytest -q
```

## Limitations

- Verdicts depend on the sources found. "Not enough evidence" is a normal outcome, not an error.
- The keyless backends have rate limits and can return results without a publish date, so time-sensitive claims ("the current CEO is ...") need care.
- Small local models sometimes pick weak sources or skip reading a page. The quote check stops invented quotes, but not a quote taken out of context; read the linked source for anything important.
- `read_page` fetches whatever URL the model picks from the search results. Run it where outbound web requests are acceptable.

## Acknowledgments

- [WebRouter](https://github.com/Nimbleway/webrouter) for routing search and extraction across keyless backends
- [Ollama](https://ollama.com/) for local models with tool calling

# errand-agent

A Telnyx agent, defined in code.

- `agent.json` — the agent: model, phone numbers, channels, tools, memory, limits, approvals. Edit it with `telnyx-acp add` / `remove`, or by hand, then `telnyx-acp validate`.
- `src/agent.ts` — the class you own. `process` is the turn; `receive`, `receiveVia`, `run`, `fetch` and `authorize` are what the CLI and the channels rely on.
- `.env.example` — the secrets the agent reads, by name only. Copy it to `.env` and fill in the values for `telnyx-acp dev`; `.env` is gitignored. Deploy reads them from the platform (`telnyx-acp add secret NAME`).
- `evals/basic.jsonl` — test conversations, one per line: `{"name", "input", "expect": {"contains", "regex", "judge", …}}`. `telnyx-acp eval` runs them.

```sh
telnyx-acp dev        # run it on this machine; text it from a second terminal
telnyx-acp deploy     # ship; the channels' webhooks now point at it
telnyx-acp invoke errand-agent --conversation <id> "hello"
telnyx-acp eval       # score the replies to evals/ (--local against dev, --ci in a pipeline)
telnyx-acp logs --tail
```

`.telnyx/` holds local state (`dev`'s `.telnyx/dev/`) and what `telnyx-acp deploy` writes; `.gitignore` keeps it, `.env` and `node_modules/` out of git.

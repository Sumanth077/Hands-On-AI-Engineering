# AGENTS.md

Context for a coding agent working in this project. It is a Telnyx agent
(`telnyx-acp`, code kind). Keep to the files below; everything else is
build output.

| file | what it is | who changes it |
|---|---|---|
| `agent.json` | the AgentSpec: name, kind, model, phone (numbers; deploy sets up calls and texts), channels, tools, memory, limits, approvals, secrets (names only) | `telnyx-acp add` / `remove` / `deploy`, or you |
| `package.json` | pins `@telnyx/edge-runtime` | `create` |
| `src/agent.ts` | the `Agent` subclass (`ErrandAgent`) | you |
| `evals/basic.jsonl` | eval cases `telnyx-acp eval` runs: one JSON object per line, `{"name", "input", "expect"}`; checks contains, notContains, regex, maxMs, tool, noTool, judge | you |
| `.env.example` | the secrets the agent reads, names only (`NAME=`); `dev` reads the values from `.env` | `create`, or you when a secret is added |
| `.env` | secret values for `telnyx-acp dev` | you; gitignored, never committed |
| `.telnyx/` | `telnyx.toml`, the mount entry and types (written by `telnyx-acp deploy`), `dev`'s local state in `.telnyx/dev/` | never by hand; gitignored |

Rules

- Run `telnyx-acp validate` after editing `agent.json`. Every problem names the field and the fix.
- Channels are existing Telnyx artifacts named by type and id (`call_control_application`, `texml_application`, `messaging_profile`, `email_domain`). The CLI never assigns numbers; `deploy` points each artifact's webhook at the agent.
- Secrets: `telnyx-acp add secret NAME` stores the value on the platform and records only the name here. Never write a value into a committed file: values for `dev` go in `.env` (gitignored), names in `.env.example`.
- Each `deploy` is a new immutable version; `telnyx-acp versions` and `rollback` move between them.

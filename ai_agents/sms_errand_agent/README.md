# SMS Errand Agent

An SMS-driven travel booking agent built with Telnyx Messaging, Telnyx Inference, Telnyx Agent Browser, and Telnyx Edge Compute that automates checkout up to the final confirmation gate and pauses for human-in-the-loop `YES`/`NO` approval.

![SMS Errand Agent Demo](assets/demo.gif)

## Overview

SMS Errand Agent accepts natural-language travel requests over SMS (or a built-in browser SMS simulator), extracts structured search parameters, navigates a deterministic booking portal up to the final review screen, captures browser screenshot evidence, and sends a concise summary asking the user to reply `YES` to submit or `NO` to stop.

If the user replies `YES` after the 5-minute cloud browser idle timeout has elapsed, the agent provisions a fresh browser session, deterministically replays the saved checkout payload, submits the booking, and texts back the confirmation code (`HRZ-XXXXXX`). All task runs, screenshots, approval decisions, elapsed timings, and itemized Telnyx usage costs are streamed to a React monitoring dashboard.

## How SMS Errand Agent Uses Telnyx

1. **Telnyx Messaging & SMS Simulator**: Inbound SMS errands arrive via Telnyx Messaging webhooks bound to an agent phone number (`receiveVia`) or via the `/sms` mobile thread simulator (`POST /rpc/simulate-sms` / `POST /api/simulate-sms`). Outbound approval prompts, confirmation receipts, and cancellation notices are sent through the ACP `TELNYX` binding or `POST /v2/messages`.
2. **Telnyx Inference (`meta-llama/Llama-3.3-70B-Instruct`)**: Raw SMS text is parsed into a structured `ParsedErrandIntent` (category, origin/destination, dates, traveler count, budget cap, and refundability constraint) via `POST /v2/ai/openai/chat/completions`, with token usage tracked per task and a deterministic keyword parser as an offline fallback.
3. **Telnyx Agent Browser & Simulation Mode**: Isolated Chromium sessions are managed through `/v2/browser_sessions` with domain allowlisting (`policy.allowed_domains`), accessibility-tree `observe` + `ref` actions (`click`, `fill`, `select`), screenshot artifact retrieval (`/artifacts/{id}`), and 5-minute idle-timeout session replay. Setting `BROWSER_SIMULATION_MODE=true` (or running against `localhost`) switches to a deterministic local browser simulator that mirrors the full lifecycle and generates inline SVG evidence captures.
4. **Telnyx Edge Compute & KV State**: The agent runs as a durable `kind: "code"` `ErrandAgent` actor (`@telnyx/edge-runtime`) deployed via `telnyx-acp`. Task records (`task:<id>` and `tasks:index`) persist across actors via Telnyx KV (`TASKS_KV` binding or `/v2/storage/kvs/{id}/keys/{key}` via `TELNYX_KV_NAMESPACE_ID`), with an automatic in-memory + local JSON fallback (`.data/tasks.json`) for local development.

## Features

- **Human-in-the-loop SMS confirmation gate**: Always stops at Step 3 Final Review and waits for an explicit `YES` or `NO` reply before submitting checkout.
- **5-minute idle timeout recovery**: Persists the complete `BookingFormData` payload before pausing so late `YES` replies automatically spin up a fresh browser session and replay the form without user intervention.
- **Live Operations Dashboard (`/`)**: Real-time polling monitor displaying incoming SMS errands, status badges (`RECEIVED`, `BROWSING`, `AWAITING_APPROVAL`, `COMPLETED`, `CANCELLED`, `FAILED`), approval cards, click-to-zoom browser screenshot gallery, session replay badges, execution timeline, and itemized Telnyx spend (`SMS`, `Inference`, `Agent Browser`).
- **Mobile SMS Simulator (`/sms`)**: Clean chat thread between a simulated user (`+14155550192`) and the agent (`+13802595380`) with a preset errand pill, quick `YES`/`NO` reply chips, and one-click **Clear Runs** reset.
- **Deterministic Demo Booking Portal (`/book` — Horizon Stays & Flights)**: Semantic HTML flight and hotel catalog (8 flights, 8 hotels across `100% Refundable` and `Non-refundable` tiers) with a 3-step checkout flow and zero third-party CAPTCHAs.

## Tech Stack

| Layer | Implementation |
| --- | --- |
| Agent Runtime | TypeScript, `@telnyx/edge-runtime` (`Agent` durable actor), `telnyx-acp` (`kind: "code"`) |
| LLM & Intent Parsing | Telnyx Inference (`meta-llama/Llama-3.3-70B-Instruct` via `/v2/ai/openai/chat/completions`) |
| Browser Automation | Telnyx Agent Browser (`/v2/browser_sessions`, accessibility `ref` actions, `/artifacts`) + local simulator |
| Messaging | Telnyx Messaging webhooks & `/v2/messages` + `/sms` web simulator |
| State & Persistence | Stateful Actor storage + Telnyx KV (`TASKS_KV` / REST API) + local JSON fallback |
| Web Frontend | React 19, Vite 6, React Router 7, Tailwind CSS v4, Lucide Icons |
| Shared Contract | Strict TypeScript schema (`types/task.ts`) shared across `agent/` and `web/` |

## Prerequisites

- **Node.js 20+** (Node.js 22.13+ required for `telnyx-acp` deployments; Node.js 24+ supports running `agent/src/local-server.ts` natively without a build step)
- **npm** (workspace package manager)
- **Telnyx account** with an API key (`TELNYX_API_KEY`) and an SMS-capable phone number (`TELNYX_FROM_NUMBER`) for live SMS and cloud browser runs
- **`telnyx-acp` CLI** (`npm install -g @telnyx/acp`) for validating and deploying to Telnyx Edge Compute
- **API billing note**: Live runs incur usage charges on your Telnyx account for SMS segments, inference tokens, and Agent Browser session minutes. Local simulation mode (`BROWSER_SIMULATION_MODE=true` + `/sms` simulator) runs without sending live SMS or provisioning cloud browser pods.

## Installation

1. **Open the project directory**

   ```bash
   git clone https://github.com/Sumanth077/Hands-On-AI-Engineering.git
   cd Hands-On-AI-Engineering/ai_agents/sms_errand_agent
   ```

2. **Install dependencies**

   ```bash
   npm install
   ```

3. **Configure the environment**

   macOS / Linux:

   ```bash
   cp agent/.env.example agent/.env
   cp web/.env.example web/.env
   ```

   Windows PowerShell:

   ```powershell
   Copy-Item agent/.env.example agent/.env
   Copy-Item web/.env.example web/.env
   ```

   Update `agent/.env` and `web/.env` with your local or deployed values. Never commit `.env` files.

## Usage

### Run Locally (Dashboard, SMS Simulator & Demo Portal)

Start the local agent API server (`http://localhost:8787`) in one terminal:

```bash
npm --workspace agent run dev:api
```

Start the React + Vite web app (`http://localhost:5173`) in a second terminal:

```bash
npm --workspace web run dev
```

Open the three views in your browser:

- `http://localhost:5173/` — Live Operations Dashboard
- `http://localhost:5173/sms` — Mobile SMS Simulator
- `http://localhost:5173/book` — Horizon Stays & Flights Demo Booking Portal

### Deploy to Telnyx Edge Compute

Bind your secrets, attach a Telnyx phone number, validate, and deploy from `agent/`:

```bash
cd agent
telnyx-acp add secret TELNYX_API_KEY
telnyx-acp add secret TELNYX_FROM_NUMBER
telnyx-acp add secret PORTAL_BASE_URL
telnyx-acp add secret TELNYX_KV_NAMESPACE_ID
telnyx-acp add phone +15551234567
telnyx-acp validate
telnyx-acp deploy
```

Invoke the deployed agent directly from the CLI:

```bash
telnyx-acp invoke errand-agent --conversation default "Find the cheapest refundable hotel in Austin from Jan 15 to Jan 18 and fill out the booking form"
```

Example request:

```text
User (+14155550192):
  Find the cheapest refundable hotel in Austin from Jan 15 to Jan 18 and fill out the booking form

Errand Agent (+15551234567):
  Found Congress Avenue Grand · Downtown Austin ($245, 100% Refundable). Form filled on Horizon Stays & Flights. Reply YES to submit or NO to stop.

User (+14155550192):
  YES

Errand Agent (+15551234567):
  Booked! Congress Avenue Grand · Downtown Austin confirmed. Code: HRZ-518904. Total: $245.
```

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELNYX_API_KEY` | _(unset)_ | Telnyx API bearer token for Inference, Agent Browser, Messaging, and KV REST calls |
| `TELNYX_FROM_NUMBER` | _(unset)_ | Agent's E.164 Telnyx SMS phone number used for outbound replies |
| `PORTAL_BASE_URL` | `http://localhost:5173` | Base URL hosting `/book` (must be publicly reachable for live cloud browser sessions) |
| `TELNYX_KV_NAMESPACE_ID` | _(unset)_ | Telnyx KV namespace ID for sharing task state across Edge Compute actors |
| `BROWSER_SIMULATION_MODE` | `auto` | Set `true` to force local browser simulation or `false` to force live `/v2/browser_sessions` |
| `VITE_AGENT_API_URL` | `http://localhost:8787` | Base URL polled by `web/` (local API or deployed Edge Compute mount URL) |
| `VITE_PORTAL_BASE_URL` | `http://localhost:5173` | Base URL of the Horizon Stays & Flights demo portal referenced by the frontend |

## Project Structure

```text
sms_errand_agent/
├── assets/
│   └── demo.gif                     # Walkthrough recording of `/`, `/sms`, and `/book`
├── types/
│   └── task.ts                      # Shared ErrandTask, screenshot, approval & cost schema
├── agent/                           # Telnyx ACP (kind: "code") Edge Compute backend
│   ├── agent.json                   # Validated Telnyx ACP agent specification
│   ├── package.json                 # @telnyx/edge-runtime & scripts
│   ├── tsconfig.json
│   ├── .env.example                 # Agent secret & configuration template
│   ├── evals/
│   │   └── basic.jsonl              # Evaluation cases for `telnyx-acp eval`
│   └── src/
│       ├── agent.ts                 # ErrandAgent durable actor (receiveVia, fetch, @rpc methods)
│       ├── workflow.ts              # Core state machine (RECEIVED -> BROWSING -> AWAITING_APPROVAL -> COMPLETED/CANCELLED)
│       ├── env.ts                   # Sync + Edge Compute `env.SECRETS` config loader
│       ├── local-server.ts          # Local Node HTTP dev server (`npm --workspace agent run dev:api`)
│       ├── api/
│       │   └── routes.ts            # CORS API handlers (tasks, task detail, simulate-sms, clear-tasks)
│       ├── browser/
│       │   └── session.ts           # Telnyx Agent Browser client, ref automation & 5m timeout replay
│       ├── messaging/
│       │   └── sms.ts               # Telnyx Inference intent parser, YES/NO classifier & SMS senders
│       ├── pricing/
│       │   └── cost.ts              # Itemized Telnyx usage cost calculator
│       └── storage/
│           └── tasks.ts             # Cross-actor TaskStore (Edge KV, KV REST API, local JSON fallback)
├── web/                             # React 19 + Vite 6 + Tailwind v4 frontend
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── .env.example                 # Frontend environment template
│   └── src/
│       ├── main.tsx
│       ├── App.tsx                  # Routes for `/`, `/sms`, and `/book`
│       ├── index.css
│       ├── lib/
│       │   ├── api.ts               # Typed polling, simulateSms & clearTasks client
│       │   ├── catalog.ts           # Deterministic Horizon Stays & Flights inventory
│       │   └── mockTasks.ts         # Offline preview tasks for dashboard inspection
│       ├── components/
│       │   ├── StatusBadge.tsx      # Task and approval status pills
│       │   ├── ApprovalCard.tsx     # Outbound prompt & user reply inspector
│       │   ├── ScreenshotGallery.tsx # Evidence thumbnails, lightbox & session replay banner
│       │   └── TimelineAndCost.tsx  # Event timeline, elapsed time & Telnyx spend table
│       └── pages/
│           ├── DashboardPage.tsx    # Live Operations Dashboard (`/`)
│           ├── SmsSimulatorPage.tsx # Mobile SMS Thread Simulator (`/sms`)
│           └── BookingPortalPage.tsx # Horizon Stays & Flights 3-step checkout (`/book`)
├── .env.example                     # Combined workspace environment reference
├── .gitignore
├── package.json                     # npm workspaces root (`agent`, `web`)
├── tsconfig.base.json
└── README.md
```

## How It Works

1. **Receive & record (`RECEIVED`)**: An inbound SMS arrives from Telnyx Messaging (`receiveVia`) or the `/sms` simulator (`POST /rpc/simulate-sms`). `ErrandWorkflow` creates an `ErrandTask` record, logs inbound SMS cost, and persists it to `TaskStore`.
2. **Parse intent (`BROWSING`)**: `parseErrandIntent()` sends the SMS text to Telnyx Inference (`POST /v2/ai/openai/chat/completions`, `meta-llama/Llama-3.3-70B-Instruct`) to extract category, route/city, dates, traveler count, max budget, and `refundableOnly`, recording prompt/completion token usage (falling back to deterministic parsing if offline).
3. **Search, fill & pause at review gate**: `BrowserController.prepareBooking()` opens an isolated browser session restricted to `PORTAL_BASE_URL`, filters Horizon Stays & Flights (`/book`), selects the cheapest matching option, fills traveler details, advances to Step 3 Final Review, captures `search_results`, `checkout_prefilled`, and `confirmation_review` screenshots, and saves `formData` along with the 5-minute `idleExpiresAt` deadline.
4. **Request approval (`AWAITING_APPROVAL`)**: The agent sends an outbound SMS summarizing the selected option, price, and refundability (`"Reply YES to submit or NO to stop."`) and pauses execution without clicking submit.
5. **Handle `YES` (or replay on timeout) / `NO`**:
   - On **`YES`**: `finalizeBooking()` checks whether the browser session is still active within its 5-minute idle window. If active, it clicks `"Confirm & Submit Booking"`. If expired, it spins up a fresh `/v2/browser_sessions` pod, navigates to `/book?optionId=...`, replays `formData`, increments `replayCount`, and submits. It captures the `booking_confirmed` screenshot, extracts the `HRZ-XXXXXX` code, closes the session, texts the confirmation receipt, and marks the task `COMPLETED`.
   - On **`NO`**: `cancelBooking()` closes any open browser session without submitting, texts a cancellation notice, and marks the task `CANCELLED`.
6. **Stream live telemetry**: Every state transition updates `elapsedMs`, `events[]`, and `cost` in `TaskStore` and actor state so the `/` dashboard and `/sms` thread stay synchronized.

## Tests

Run TypeScript checks, production frontend build, and Telnyx ACP manifest validation:

```bash
npm --workspace agent run typecheck
npm --workspace web run build
cd agent && telnyx-acp validate
```

On Windows PowerShell (if script execution policy blocks `.ps1` shims), use `npm.cmd` and `telnyx-acp.cmd`:

```powershell
npm.cmd --workspace agent run typecheck
npm.cmd --workspace web run build
cd agent; telnyx-acp.cmd validate
```

## Official Documentation

- [Telnyx Messaging API](https://developers.telnyx.com/docs/messaging)
- [Telnyx AI Inference (OpenAI-Compatible Chat Completions)](https://developers.telnyx.com/docs/inference)
- [Telnyx Agent Browser Sessions](https://developers.telnyx.com/docs/ai-assistants)
- [Telnyx Edge Compute & Agent Control Plane](https://developers.telnyx.com)
- [Hands-On AI Engineering Repository](https://github.com/Sumanth077/Hands-On-AI-Engineering)

[Back to top](#sms-errand-agent)

import type { TaskDetailResponse, TaskListResponse } from "@shared/task";
import {
  resolveAgentConfig,
  resolveAgentConfigAsync,
  type AgentBindings,
  type ResolvedAgentConfig,
} from "../env.ts";
import { TaskStore } from "../storage/tasks.ts";
import { ErrandWorkflow, type WorkflowCallbacks } from "../workflow.ts";

export interface ApiRouteDeps {
  env?: AgentBindings;
  config?: ResolvedAgentConfig;
  store?: TaskStore;
  workflow?: ErrandWorkflow;
  callbacks?: WorkflowCallbacks & {
    onTasksCleared?: () => Promise<void> | void;
  };
}

export function buildCorsHeaders(allowedOrigin: string): Headers {
  const headers = new Headers();
  headers.set("Access-Control-Allow-Origin", allowedOrigin || "*");
  headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
  headers.set("Access-Control-Max-Age", "86400");
  return headers;
}

function jsonResponse(body: unknown, status: number, allowedOrigin: string): Response {
  const headers = buildCorsHeaders(allowedOrigin);
  headers.set("Content-Type", "application/json; charset=utf-8");
  headers.set("Cache-Control", "no-store");
  return new Response(JSON.stringify(body), { status, headers });
}

interface SimulateSmsPayload {
  from?: unknown;
  text?: unknown;
  forceSessionExpired?: unknown;
}

/**
 * Normalizes request paths by stripping any Telnyx Edge Compute mount prefix
 * (`/agents/<agent-name>/<conversation>`) and trailing slashes.
 */
export function normalizeApiPathname(rawPathname: string): string {
  const stripped = rawPathname.replace(/^\/agents\/[^/]+\/[^/]+/, "") || "/";
  return stripped.replace(/\/+$/, "") || "/";
}

function parseBodyJson(raw: string): unknown {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  return JSON.parse(trimmed);
}

/**
 * Unwraps either a plain JSON object `{ ... }` or an ACP RPC JSON array `[{ ... }]`
 * so `POST /agents/errand-agent/default/rpc/simulate-sms` works with both curl JSON
 * and standard `AgentHttpServer` RPC array arguments.
 */
function unwrapRpcPayload(parsed: unknown): Record<string, unknown> {
  if (Array.isArray(parsed)) {
    const first = parsed[0];
    if (first && typeof first === "object" && !Array.isArray(first)) {
      return first as Record<string, unknown>;
    }
    return {};
  }
  if (parsed && typeof parsed === "object") {
    return parsed as Record<string, unknown>;
  }
  return {};
}

/**
 * Handles custom Errand Agent HTTP endpoints across both:
 *
 * 1. **Telnyx Edge Compute (`telnyx-acp` `mountAgents`) routes** forwarded into `ErrandAgent.fetch`:
 *    - `GET  /agents/<name>/<conv>?api=tasks` -> `{ tasks, total, updatedAt }`
 *    - `GET  /agents/<name>/<conv>?api=task&id=<id>` -> `{ task }`
 *    - `POST /agents/<name>/<conv>/rpc/tasks` -> `{ tasks, total, updatedAt }`
 *    - `POST /agents/<name>/<conv>/rpc/task` -> `{ task }`
 *    - `POST /agents/<name>/<conv>/rpc/simulate-sms` (or `/rpc/simulateSms`) -> `{ task, replyText, simulated: true }`
 *
 * 2. **Standalone / local server routes**:
 *    - `OPTIONS /api/*` (CORS preflight)
 *    - `GET  /api/tasks` -> `{ tasks, total, updatedAt }`
 *    - `GET  /api/tasks/:id` -> `{ task }`
 *    - `POST /api/simulate-sms` -> `{ task, replyText, simulated: true }`
 *
 * Returns `null` for all other paths (e.g. plain SSE `GET /agents/<name>/<conv>` or
 * `POST .../rpc/receive`) so `ErrandAgent.fetch` falls through to `AgentHttpServer`.
 */
export async function handleApiRequest(
  req: Request,
  deps: ApiRouteDeps,
): Promise<Response | null> {
  const url = new URL(req.url);
  const pathname = normalizeApiPathname(url.pathname);
  const apiQuery = url.searchParams.get("api");

  const isLegacyApiPath = pathname === "/api" || pathname.startsWith("/api/");
  const isQueryApiCall = req.method === "GET" && pathname === "/" && apiQuery !== null;
  const isMountedRpcApiCall =
    req.method === "POST" &&
    (pathname === "/rpc/tasks" ||
      pathname === "/rpc/task" ||
      pathname === "/rpc/simulate-sms" ||
      pathname === "/rpc/simulateSms" ||
      pathname === "/rpc/clear-tasks" ||
      pathname === "/rpc/clearTasks");

  if (!isLegacyApiPath && !isQueryApiCall && !isMountedRpcApiCall) {
    return null;
  }

  const config =
    deps.config ??
    (deps.env?.SECRETS ? await resolveAgentConfigAsync(deps.env) : resolveAgentConfig(deps.env));
  const allowedOrigin = config.allowedOrigin;

  if (req.method === "OPTIONS") {
    return new Response(null, {
      status: 204,
      headers: buildCorsHeaders(allowedOrigin),
    });
  }

  const store = deps.store ?? new TaskStore(deps.env, config);

  // List tasks: GET /api/tasks | GET /?api=tasks | POST /rpc/tasks
  if (
    (req.method === "GET" && pathname === "/api/tasks") ||
    (isQueryApiCall && apiQuery === "tasks") ||
    (req.method === "POST" && pathname === "/rpc/tasks")
  ) {
    const tasks = await store.list();
    const payload: TaskListResponse = {
      tasks,
      total: tasks.length,
      updatedAt: new Date().toISOString(),
    };
    return jsonResponse(payload, 200, allowedOrigin);
  }

  // Get task by ID: GET /api/tasks/:id | GET /?api=task&id=... | POST /rpc/task
  const taskMatch = pathname.match(/^\/api\/tasks\/([^/]+)$/);
  if (
    (req.method === "GET" && taskMatch?.[1]) ||
    (isQueryApiCall && apiQuery === "task") ||
    (req.method === "POST" && pathname === "/rpc/task")
  ) {
    let taskId = taskMatch?.[1] ? decodeURIComponent(taskMatch[1]) : url.searchParams.get("id") ?? "";
    if (!taskId && req.method === "POST") {
      try {
        const parsed = parseBodyJson(await req.text());
        if (Array.isArray(parsed) && typeof parsed[0] === "string") {
          taskId = parsed[0];
        } else {
          const unwrapped = unwrapRpcPayload(parsed);
          if (typeof unwrapped.id === "string") taskId = unwrapped.id;
        }
      } catch {
        return jsonResponse(
          { error: "invalid_json", message: "Request body must be valid JSON" },
          400,
          allowedOrigin,
        );
      }
    }

    taskId = taskId.trim();
    if (!taskId) {
      return jsonResponse(
        { error: "validation_error", message: 'Query/body parameter "id" is required' },
        400,
        allowedOrigin,
      );
    }

    const task = await store.get(taskId);
    if (!task) {
      return jsonResponse(
        { error: "not_found", message: `Task "${taskId}" not found` },
        404,
        allowedOrigin,
      );
    }
    const payload: TaskDetailResponse = { task };
    return jsonResponse(payload, 200, allowedOrigin);
  }

  // Clear all tasks: POST /api/clear-tasks | POST /rpc/clear-tasks | POST /rpc/clearTasks
  if (
    req.method === "POST" &&
    (pathname === "/api/clear-tasks" ||
      pathname === "/rpc/clear-tasks" ||
      pathname === "/rpc/clearTasks")
  ) {
    const { deletedCount } = await store.clear();
    if (deps.callbacks?.onTasksCleared) {
      await deps.callbacks.onTasksCleared();
    }
    return jsonResponse(
      {
        cleared: true,
        deletedCount,
        tasks: [],
        total: 0,
        updatedAt: new Date().toISOString(),
      },
      200,
      allowedOrigin,
    );
  }

  // Simulate SMS: POST /api/simulate-sms | POST /rpc/simulate-sms | POST /rpc/simulateSms
  if (
    req.method === "POST" &&
    (pathname === "/api/simulate-sms" ||
      pathname === "/rpc/simulate-sms" ||
      pathname === "/rpc/simulateSms")
  ) {
    let parsedRaw: unknown;
    try {
      parsedRaw = parseBodyJson(await req.text());
    } catch {
      return jsonResponse(
        { error: "invalid_json", message: "Request body must be valid JSON" },
        400,
        allowedOrigin,
      );
    }

    const parsed = unwrapRpcPayload(parsedRaw) as SimulateSmsPayload;
    const from = typeof parsed.from === "string" ? parsed.from.trim() : "";
    const text = typeof parsed.text === "string" ? parsed.text.trim() : "";
    const forceSessionExpired = Boolean(parsed.forceSessionExpired);

    if (!from || !text) {
      return jsonResponse(
        {
          error: "validation_error",
          message: 'Both "from" (E.164 phone) and "text" (SMS body) are required',
        },
        400,
        allowedOrigin,
      );
    }

    const workflow = deps.workflow ?? new ErrandWorkflow(deps.env, store, config);
    const result = await workflow.handleInboundSms(
      {
        from,
        text,
        simulationMode: true,
        forceSessionExpired,
      },
      deps.callbacks,
    );

    return jsonResponse(
      {
        task: result.task,
        replyText: result.replyText,
        simulated: true,
      },
      200,
      allowedOrigin,
    );
  }

  return jsonResponse(
    { error: "not_found", message: `Unsupported route ${req.method} ${pathname}` },
    404,
    allowedOrigin,
  );
}

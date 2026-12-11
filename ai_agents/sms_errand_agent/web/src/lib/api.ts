import type { ErrandTask, TaskDetailResponse, TaskListResponse } from "@shared/task";

const DEFAULT_API_URL = "http://localhost:8787";
const DEFAULT_POLL_MS = 2000;

export function getAgentApiBaseUrl(): string {
  const configured = import.meta.env.VITE_AGENT_API_URL as string | undefined;
  return (configured?.trim() || DEFAULT_API_URL).replace(/\/+$/, "");
}

/**
 * Returns `true` when `VITE_AGENT_API_URL` targets a Telnyx ACP `mountAgents` actor URL
 * (`/agents/<agent-name>/<conversation>`), where `mountAgents` only forwards the exact
 * actor address (`GET`) and `/rpc/<method>` (`POST`) into `ErrandAgent.fetch`.
 */
export function isMountedAgentUrl(baseUrl = getAgentApiBaseUrl()): boolean {
  try {
    return /^\/agents\/[^/]+\/[^/]+$/.test(new URL(baseUrl).pathname.replace(/\/+$/, ""));
  } catch {
    return /\/agents\/[^/]+\/[^/]+$/.test(baseUrl);
  }
}

export function getTasksEndpointUrl(baseUrl = getAgentApiBaseUrl()): string {
  return isMountedAgentUrl(baseUrl) ? `${baseUrl}?api=tasks` : `${baseUrl}/api/tasks`;
}

export function getTaskDetailEndpointUrl(id: string, baseUrl = getAgentApiBaseUrl()): string {
  return isMountedAgentUrl(baseUrl)
    ? `${baseUrl}?api=task&id=${encodeURIComponent(id)}`
    : `${baseUrl}/api/tasks/${encodeURIComponent(id)}`;
}

export function getSimulateSmsEndpointUrl(baseUrl = getAgentApiBaseUrl()): string {
  return isMountedAgentUrl(baseUrl)
    ? `${baseUrl}/rpc/simulate-sms`
    : `${baseUrl}/api/simulate-sms`;
}

export function getClearTasksEndpointUrl(baseUrl = getAgentApiBaseUrl()): string {
  return isMountedAgentUrl(baseUrl)
    ? `${baseUrl}/rpc/clear-tasks`
    : `${baseUrl}/api/clear-tasks`;
}

export function getPollIntervalMs(): number {
  const raw = import.meta.env.VITE_POLL_INTERVAL_MS as string | undefined;
  const parsed = raw ? Number.parseInt(raw, 10) : NaN;
  return Number.isFinite(parsed) && parsed >= 500 ? parsed : DEFAULT_POLL_MS;
}

export async function fetchTasks(signal?: AbortSignal): Promise<TaskListResponse> {
  const url = getTasksEndpointUrl();
  const response = await fetch(url, {
    method: "GET",
    signal,
  });

  if (!response.ok) {
    throw new Error(`Agent API returned ${response.status} ${response.statusText}`);
  }

  return (await response.json()) as TaskListResponse;
}

export async function fetchTaskById(
  id: string,
  signal?: AbortSignal,
): Promise<TaskDetailResponse> {
  const url = getTaskDetailEndpointUrl(id);
  const response = await fetch(url, {
    method: "GET",
    signal,
  });

  if (!response.ok) {
    throw new Error(`Agent API returned ${response.status} ${response.statusText}`);
  }

  return (await response.json()) as TaskDetailResponse;
}

export async function simulateSms(payload: {
  from: string;
  text: string;
  forceSessionExpired?: boolean;
}): Promise<{ task: ErrandTask; replyText: string; simulated: boolean }> {
  const baseUrl = getAgentApiBaseUrl();
  const url = getSimulateSmsEndpointUrl(baseUrl);
  // On mounted Telnyx Edge Compute endpoints, `text/plain` avoids a CORS OPTIONS preflight
  // (which `mountAgents` rejects when `cors` is not configured at the gateway level).
  const contentType = isMountedAgentUrl(baseUrl)
    ? "text/plain;charset=UTF-8"
    : "application/json";

  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": contentType },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(`Simulate SMS returned ${response.status} ${response.statusText}`);
  }

  return (await response.json()) as {
    task: ErrandTask;
    replyText: string;
    simulated: boolean;
  };
}

export async function clearTasks(): Promise<{ cleared: boolean; deletedCount: number }> {
  const baseUrl = getAgentApiBaseUrl();
  const url = getClearTasksEndpointUrl(baseUrl);
  const contentType = isMountedAgentUrl(baseUrl)
    ? "text/plain;charset=UTF-8"
    : "application/json";

  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": contentType },
    body: JSON.stringify({}),
  });

  if (!response.ok) {
    throw new Error(`Clear tasks returned ${response.status} ${response.statusText}`);
  }

  return (await response.json()) as { cleared: boolean; deletedCount: number };
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0.0s";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const totalSeconds = ms / 1000;
  if (totalSeconds < 60) return `${totalSeconds.toFixed(1)}s`;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = Math.round(totalSeconds % 60);
  return `${minutes}m ${seconds}s`;
}

export function formatUsd(amount: number, decimals = 4): string {
  if (!Number.isFinite(amount)) return "$0.00";
  return `$${amount.toFixed(decimals)}`;
}

export function formatTimestamp(iso?: string): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

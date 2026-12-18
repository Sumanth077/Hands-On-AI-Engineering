import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  Inbox,
  MessageSquare,
  Plane,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import type { ErrandTask } from "@shared/task";
import { ApprovalCard } from "../components/ApprovalCard";
import { ScreenshotGallery } from "../components/ScreenshotGallery";
import { TaskStatusBadge } from "../components/StatusBadge";
import { TimelineAndCost } from "../components/TimelineAndCost";
import {
  clearTasks,
  fetchTasks,
  formatDurationMs,
  formatTimestamp,
  formatUsd,
  getPollIntervalMs,
  getTasksEndpointUrl,
} from "../lib/api";
import { MOCK_ERRAND_TASKS } from "../lib/mockTasks";

type ConnectionStatus = "connecting" | "live" | "offline" | "preview";

export function DashboardPage() {
  const [usePreviewFallback, setUsePreviewFallback] = useState<boolean>(false);
  const [liveTasks, setLiveTasks] = useState<ErrandTask[]>([]);
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>("connecting");
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const [isClearing, setIsClearing] = useState<boolean>(false);
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);

  const tasksEndpointUrl = getTasksEndpointUrl();
  const pollIntervalMs = getPollIntervalMs();

  const pollNow = useCallback(async (signal?: AbortSignal) => {
    setIsRefreshing(true);
    try {
      const data = await fetchTasks(signal);
      setLiveTasks(data.tasks);
      setLastSyncedAt(data.updatedAt || new Date().toISOString());
      setConnectionStatus("live");
      setApiError(null);
    } catch (err) {
      if (signal?.aborted) return;
      const message = err instanceof Error ? err.message : "Unable to reach agent API";
      setApiError(message);
      setConnectionStatus("offline");
    } finally {
      if (!signal?.aborted) setIsRefreshing(false);
    }
  }, []);

  const handleClearRuns = useCallback(async () => {
    setIsClearing(true);
    try {
      await clearTasks();
      setLiveTasks([]);
      setSelectedTaskId(null);
      setApiError(null);
      await pollNow();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to clear tasks";
      setApiError(message);
    } finally {
      setIsClearing(false);
    }
  }, [pollNow]);

  useEffect(() => {
    if (usePreviewFallback) {
      setConnectionStatus("preview");
      return;
    }

    const controller = new AbortController();
    void pollNow(controller.signal);

    const timer = window.setInterval(() => {
      void pollNow(controller.signal);
    }, pollIntervalMs);

    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [pollIntervalMs, pollNow, usePreviewFallback]);

  const tasks = usePreviewFallback ? MOCK_ERRAND_TASKS : liveTasks;

  const selectedTask = useMemo(() => {
    if (tasks.length === 0) return null;
    if (selectedTaskId) {
      const match = tasks.find((t) => t.id === selectedTaskId);
      if (match) return match;
    }
    return tasks[0] ?? null;
  }, [tasks, selectedTaskId]);

  const metrics = useMemo(() => {
    const totalTasks = tasks.length;
    const avgElapsedMs =
      totalTasks > 0
        ? tasks.reduce((sum, task) => sum + (task.elapsedMs || 0), 0) / totalTasks
        : 0;
    const totalSpendUsd = tasks.reduce((sum, task) => sum + (task.cost?.totalUsd || 0), 0);
    const awaitingApprovalCount = tasks.filter((t) => t.status === "AWAITING_APPROVAL").length;
    return { totalTasks, avgElapsedMs, totalSpendUsd, awaitingApprovalCount };
  }, [tasks]);

  const statusIndicator = (() => {
    if (usePreviewFallback) {
      return {
        label: "Preview Mode (Mock Data)",
        dot: "bg-blue-600",
        pill: "border-blue-200 bg-blue-50 text-blue-800",
      };
    }
    if (connectionStatus === "live") {
      return {
        label: "Connected · Live Polling",
        dot: "bg-emerald-600",
        pill: "border-emerald-200 bg-emerald-50 text-emerald-800",
      };
    }
    if (connectionStatus === "connecting") {
      return {
        label: "Connecting...",
        dot: "bg-slate-400",
        pill: "border-slate-200 bg-slate-50 text-slate-600",
      };
    }
    return {
      label: "Agent API Offline",
      dot: "bg-amber-600",
      pill: "border-amber-200 bg-amber-50 text-amber-900",
    };
  })();

  return (
    <div className="min-h-screen bg-white text-slate-900">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded border border-slate-900 bg-slate-900 font-mono text-xs font-semibold text-white">
              EA
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                Telnyx Errand Agent
              </h1>
              <p className="text-xs text-slate-500">
                SMS-Driven Cloud Browser Concierge · Live Operations Dashboard
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Connection Status Pill */}
            <span
              className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-medium ${statusIndicator.pill}`}
              title={`Polling ${tasksEndpointUrl}`}
            >
              <span className={`h-2 w-2 rounded-full ${statusIndicator.dot}`} />
              {statusIndicator.label}
            </span>

            {/* Mock/Preview Fallback Toggle */}
            <button
              type="button"
              onClick={() => setUsePreviewFallback((prev) => !prev)}
              aria-pressed={usePreviewFallback}
              className={`inline-flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium ${
                usePreviewFallback
                  ? "border-blue-700 bg-blue-700 text-white hover:bg-blue-800"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {usePreviewFallback ? "Exit Preview" : "Preview Mock Data"}
            </button>

            {/* Manual Refresh & Clear Runs */}
            {!usePreviewFallback && (
              <>
                <button
                  type="button"
                  onClick={() => void pollNow()}
                  disabled={isRefreshing}
                  aria-label="Refresh tasks"
                  className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`} />
                  Refresh
                </button>

                <button
                  type="button"
                  onClick={() => void handleClearRuns()}
                  disabled={isClearing}
                  aria-label="Clear all runs"
                  className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  {isClearing ? "Clearing..." : "Clear Runs"}
                </button>
              </>
            )}

            {/* SMS Simulator Link */}
            <Link
              to="/sms"
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-300 hover:bg-slate-50"
            >
              <MessageSquare className="h-3.5 w-3.5" />
              Open SMS Simulator
            </Link>

            {/* Demo Portal Link */}
            <Link
              to="/book"
              className="inline-flex items-center gap-1.5 rounded border border-slate-900 bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
            >
              Demo Portal (/book)
              <ExternalLink className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      {/* Aggregate Summary Strip */}
      <section aria-label="Aggregate Metrics" className="border-b border-slate-200 bg-slate-50">
        <div className="mx-auto grid max-w-7xl grid-cols-2 divide-y divide-slate-200 px-6 sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          <div className="py-3.5 sm:pr-6">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Total Tasks
            </p>
            <p className="mt-1 font-mono text-xl font-semibold text-slate-900">
              {metrics.totalTasks}
            </p>
          </div>

          <div className="py-3.5 sm:px-6">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Awaiting Approval
            </p>
            <p className="mt-1 font-mono text-xl font-semibold text-amber-700">
              {metrics.awaitingApprovalCount}
            </p>
          </div>

          <div className="py-3.5 sm:px-6">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Avg Elapsed Time
            </p>
            <p className="mt-1 font-mono text-xl font-semibold text-slate-900">
              {formatDurationMs(metrics.avgElapsedMs)}
            </p>
          </div>

          <div className="py-3.5 sm:pl-6">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Total Telnyx Spend
            </p>
            <p className="mt-1 font-mono text-xl font-semibold text-emerald-700">
              {formatUsd(metrics.totalSpendUsd)}
            </p>
          </div>
        </div>
      </section>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-6 py-6">
        {/* Offline Banner with Quick Preview CTA */}
        {!usePreviewFallback && connectionStatus === "offline" && (
          <div
            role="status"
            className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 text-amber-700" />
              <span>
                Could not reach <span className="font-mono font-semibold">{tasksEndpointUrl}</span>
                {apiError ? ` (${apiError})` : ""}. Start the Telnyx agent backend or switch to
                Preview Mode to inspect realistic sample errands.
              </span>
            </div>
            <button
              type="button"
              onClick={() => setUsePreviewFallback(true)}
              className="rounded border border-amber-400 bg-white px-3 py-1.5 text-xs font-semibold text-amber-900 hover:bg-amber-100"
            >
              Load Preview Data
            </button>
          </div>
        )}

        {/* Two-Column Master-Detail Layout */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT COLUMN: Incoming SMS Errands List */}
          <aside className="lg:col-span-4">
            <div className="rounded border border-slate-200 bg-white">
              <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
                <div className="flex items-center gap-2">
                  <Inbox className="h-4 w-4 text-slate-600" />
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    Incoming SMS Errands ({tasks.length})
                  </h2>
                </div>
                {lastSyncedAt && !usePreviewFallback && (
                  <span className="font-mono text-[10px] text-slate-400">
                    Synced {formatTimestamp(lastSyncedAt)}
                  </span>
                )}
              </div>

              {tasks.length === 0 ? (
                <div className="p-8 text-center">
                  <MessageSquare className="mx-auto h-6 w-6 text-slate-300" />
                  <p className="mt-2 text-sm font-medium text-slate-700">No SMS errands yet</p>
                  <p className="mt-1 text-xs text-slate-500">
                    Send an SMS to your Telnyx agent number or enable Preview Mode above.
                  </p>
                </div>
              ) : (
                <ul className="divide-y divide-slate-200">
                  {tasks.map((task) => {
                    const isSelected = selectedTask?.id === task.id;
                    return (
                      <li key={task.id}>
                        <button
                          type="button"
                          onClick={() => setSelectedTaskId(task.id)}
                          aria-current={isSelected ? "true" : undefined}
                          className={`block w-full px-4 py-3.5 text-left transition-colors ${
                            isSelected ? "bg-slate-50" : "bg-white hover:bg-slate-50/70"
                          }`}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono text-xs font-semibold text-slate-900">
                              {task.incomingSms.from}
                            </span>
                            <TaskStatusBadge status={task.status} />
                          </div>

                          <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-slate-700">
                            &ldquo;{task.incomingSms.text}&rdquo;
                          </p>

                          <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] text-slate-500">
                            <span>{formatTimestamp(task.incomingSms.receivedAt)}</span>
                            <span>
                              {formatDurationMs(task.elapsedMs)} · {formatUsd(task.cost.totalUsd)}
                            </span>
                          </div>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </aside>

          {/* RIGHT COLUMN: Selected Task Detail Inspector */}
          <div className="space-y-5 lg:col-span-8">
            {!selectedTask ? (
              <div className="rounded border border-slate-200 bg-slate-50 p-12 text-center">
                <p className="text-sm font-medium text-slate-700">Select an errand task to inspect</p>
                <p className="mt-1 text-xs text-slate-500">
                  Live status, browser screenshots, SMS approvals, and Telnyx usage costs appear
                  here.
                </p>
              </div>
            ) : (
              <>
                {/* Selected Task Banner */}
                <div className="rounded border border-slate-200 bg-white p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="font-mono text-[11px] text-slate-500">
                        TASK ID: {selectedTask.id} · CONV: {selectedTask.conversationId}
                      </p>
                      <h2 className="mt-1 text-base font-semibold text-slate-900">
                        {selectedTask.selectedOption
                          ? selectedTask.selectedOption.title
                          : `Errand from ${selectedTask.incomingSms.from}`}
                      </h2>
                    </div>
                    <TaskStatusBadge status={selectedTask.status} />
                  </div>

                  {/* Confirmed Receipt Strip */}
                  {selectedTask.confirmation && (
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs text-emerald-900">
                      <div className="flex items-center gap-2">
                        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" />
                        <span>
                          Confirmed{" "}
                          <span className="font-mono font-bold">
                            {selectedTask.confirmation.confirmationCode}
                          </span>{" "}
                          — {selectedTask.confirmation.summary}
                        </span>
                      </div>
                      <span className="font-mono font-semibold">
                        ${selectedTask.confirmation.totalChargedUsd.toFixed(2)} USD
                      </span>
                    </div>
                  )}

                  {/* Error Strip */}
                  {selectedTask.error && (
                    <div className="mt-4 rounded border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900">
                      <span className="font-mono font-semibold">{selectedTask.error.code}:</span>{" "}
                      {selectedTask.error.message} ({formatTimestamp(selectedTask.error.at)})
                    </div>
                  )}
                </div>

                {/* Incoming Request & Parsed Intent */}
                <section
                  aria-labelledby="request-intent-heading"
                  className="rounded border border-slate-200 bg-white p-5"
                >
                  <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
                    <MessageSquare className="h-4 w-4 text-slate-600" />
                    <h3
                      id="request-intent-heading"
                      className="text-xs font-semibold uppercase tracking-wider text-slate-700"
                    >
                      Incoming SMS Request &amp; Parsed Intent
                    </h3>
                  </div>

                  <div className="mt-4 space-y-4">
                    <div className="rounded border border-slate-200 bg-slate-50 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-500">
                        <span>
                          From {selectedTask.incomingSms.from} → {selectedTask.incomingSms.to}
                        </span>
                        <span>{formatTimestamp(selectedTask.incomingSms.receivedAt)}</span>
                      </div>
                      <p className="mt-2 text-sm text-slate-900">
                        &ldquo;{selectedTask.incomingSms.text}&rdquo;
                      </p>
                    </div>

                    {selectedTask.parsedIntent && (
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Category</p>
                          <p className="mt-0.5 inline-flex items-center gap-1 text-xs font-semibold capitalize text-slate-900">
                            <Plane className="h-3.5 w-3.5 text-slate-500" />
                            {selectedTask.parsedIntent.category}
                          </p>
                        </div>

                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Route / Destination</p>
                          <p className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                            {selectedTask.parsedIntent.origin
                              ? `${selectedTask.parsedIntent.origin} → ${selectedTask.parsedIntent.destination}`
                              : selectedTask.parsedIntent.destination}
                          </p>
                        </div>

                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Refundable Constraint</p>
                          <p className="mt-0.5 inline-flex items-center gap-1 text-xs font-semibold text-slate-900">
                            <ShieldCheck
                              className={`h-3.5 w-3.5 ${
                                selectedTask.parsedIntent.refundableOnly
                                  ? "text-emerald-600"
                                  : "text-slate-400"
                              }`}
                            />
                            {selectedTask.parsedIntent.refundableOnly
                              ? "Refundable Only"
                              : "Any Tier"}
                          </p>
                        </div>

                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Dates</p>
                          <p className="mt-0.5 font-mono text-xs text-slate-900">
                            {selectedTask.parsedIntent.departDate ??
                              selectedTask.parsedIntent.checkInDate ??
                              "—"}
                            {selectedTask.parsedIntent.returnDate ||
                            selectedTask.parsedIntent.checkOutDate
                              ? ` → ${
                                  selectedTask.parsedIntent.returnDate ??
                                  selectedTask.parsedIntent.checkOutDate
                                }`
                              : ""}
                          </p>
                        </div>

                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Travelers</p>
                          <p className="mt-0.5 font-mono text-xs text-slate-900">
                            {selectedTask.parsedIntent.travelers}
                          </p>
                        </div>

                        <div className="rounded border border-slate-200 p-3">
                          <p className="text-[11px] text-slate-500">Max Budget</p>
                          <p className="mt-0.5 font-mono text-xs text-slate-900">
                            {selectedTask.parsedIntent.maxPriceUsd
                              ? `$${selectedTask.parsedIntent.maxPriceUsd} USD`
                              : "No cap"}
                          </p>
                        </div>
                      </div>
                    )}

                    {/* Selected Option Compact Summary */}
                    {selectedTask.selectedOption && (
                      <div className="flex flex-wrap items-center justify-between gap-3 rounded border border-slate-200 bg-slate-50 p-3.5 text-xs">
                        <div>
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-semibold text-slate-900">
                              {selectedTask.selectedOption.title}
                            </span>
                            <span
                              className={`inline-flex rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                                selectedTask.selectedOption.refundable
                                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                                  : "border-slate-200 bg-white text-slate-700"
                              }`}
                            >
                              {selectedTask.selectedOption.refundable
                                ? "100% Refundable"
                                : "Non-refundable"}
                            </span>
                          </div>
                          <p className="mt-0.5 text-slate-600">
                            {selectedTask.selectedOption.cancellationPolicy}
                          </p>
                        </div>
                        <p className="font-mono text-sm font-semibold text-slate-900">
                          ${selectedTask.selectedOption.priceUsd.toFixed(2)} USD
                        </p>
                      </div>
                    )}
                  </div>
                </section>

                {/* Human-in-the-Loop Approval Card */}
                <ApprovalCard
                  approval={selectedTask.approval}
                  userPhone={selectedTask.incomingSms.from}
                />

                {/* Browser Evidence Gallery */}
                <ScreenshotGallery
                  screenshots={selectedTask.screenshots}
                  browserSession={selectedTask.browserSession}
                />

                {/* Execution Timeline & Cost Breakdown */}
                <TimelineAndCost
                  events={selectedTask.events}
                  elapsedMs={selectedTask.elapsedMs}
                  cost={selectedTask.cost}
                />
              </>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

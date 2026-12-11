import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import {
  ArrowLeft,
  CheckCircle2,
  ExternalLink,
  Phone,
  RefreshCw,
  Send,
  Smartphone,
  Trash2,
} from "lucide-react";
import type { ErrandTask } from "@shared/task";
import { TaskStatusBadge } from "../components/StatusBadge";
import {
  clearTasks,
  fetchTasks,
  formatTimestamp,
  getPollIntervalMs,
  simulateSms,
} from "../lib/api";

const DEFAULT_USER_PHONE = "+14155550192";
const AGENT_PHONE = "+13802595380";
const PRESET_MESSAGE =
  "Find the cheapest refundable hotel in Austin from Jan 15 to Jan 18 and fill out the booking form";

interface ThreadMessage {
  id: string;
  sender: "user" | "agent";
  text: string;
  timestamp: string;
  variant?: "default" | "approval" | "confirmed" | "cancelled" | "error";
  confirmationCode?: string;
}

function normalizePhone(phone: string): string {
  return phone.trim().replace(/[\s()-]/g, "");
}

function buildThreadMessages(tasksForPhone: ErrandTask[]): ThreadMessage[] {
  const chronological = [...tasksForPhone].sort(
    (a, b) => Date.parse(a.createdAt) - Date.parse(b.createdAt),
  );

  const messages: ThreadMessage[] = [];

  for (const task of chronological) {
    // 1. User's initial inbound SMS errand
    messages.push({
      id: `${task.id}-inbound`,
      sender: "user",
      text: task.incomingSms.text,
      timestamp: task.incomingSms.receivedAt,
    });

    // 2. Agent's approval prompt SMS (when paused at final review)
    if (task.approval.promptText) {
      messages.push({
        id: `${task.id}-prompt`,
        sender: "agent",
        text: task.approval.promptText,
        timestamp: task.approval.requestedAt ?? task.updatedAt,
        variant: "approval",
      });
    }

    // 3. User's YES / NO approval reply
    if (task.approval.replyText) {
      messages.push({
        id: `${task.id}-reply`,
        sender: "user",
        text: task.approval.replyText,
        timestamp: task.approval.respondedAt ?? task.updatedAt,
      });
    }

    // 4. Agent's final receipt (confirmation, cancellation, or error)
    if (task.status === "COMPLETED" && task.confirmation) {
      const title = task.selectedOption?.title ?? "Your booking";
      messages.push({
        id: `${task.id}-confirmed`,
        sender: "agent",
        text: `Booked! ${title} confirmed. Code: ${task.confirmation.confirmationCode}. Total: $${task.confirmation.totalChargedUsd}.`,
        timestamp: task.confirmation.confirmedAt ?? task.completedAt ?? task.updatedAt,
        variant: "confirmed",
        confirmationCode: task.confirmation.confirmationCode,
      });
    } else if (task.status === "CANCELLED") {
      const title = task.selectedOption?.title ?? "your requested trip";
      messages.push({
        id: `${task.id}-cancelled`,
        sender: "agent",
        text: `Stopped. Booking for ${title} was cancelled—no charges made.`,
        timestamp: task.completedAt ?? task.updatedAt,
        variant: "cancelled",
      });
    } else if (task.status === "FAILED" && task.error) {
      messages.push({
        id: `${task.id}-failed`,
        sender: "agent",
        text: `Could not complete your booking request: ${task.error.message}`,
        timestamp: task.error.at ?? task.updatedAt,
        variant: "error",
      });
    }
  }

  return messages;
}

export function SmsSimulatorPage() {
  const [userPhone, setUserPhone] = useState<string>(DEFAULT_USER_PHONE);
  const [draft, setDraft] = useState<string>("");
  const [allTasks, setAllTasks] = useState<ErrandTask[]>([]);
  const [connectionState, setConnectionState] = useState<"connecting" | "live" | "offline">(
    "connecting",
  );
  const [isSending, setIsSending] = useState<boolean>(false);
  const [isClearing, setIsClearing] = useState<boolean>(false);
  const [pendingOutbound, setPendingOutbound] = useState<ThreadMessage | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);

  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const pollIntervalMs = getPollIntervalMs();

  const pollTasks = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await fetchTasks(signal);
      setAllTasks(data.tasks);
      setConnectionState("live");
    } catch {
      if (signal?.aborted) return;
      setConnectionState("offline");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void pollTasks(controller.signal);

    const timer = window.setInterval(() => {
      void pollTasks(controller.signal);
    }, pollIntervalMs);

    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [pollIntervalMs, pollTasks]);

  const phoneTasks = useMemo(() => {
    const target = normalizePhone(userPhone);
    return allTasks.filter((t) => normalizePhone(t.incomingSms.from) === target);
  }, [allTasks, userPhone]);

  const latestTask = phoneTasks[0] ?? null;
  const awaitingApprovalTask = useMemo(
    () => phoneTasks.find((t) => t.status === "AWAITING_APPROVAL") ?? null,
    [phoneTasks],
  );

  const threadMessages = useMemo(() => {
    const persisted = buildThreadMessages(phoneTasks);
    if (pendingOutbound) {
      return [...persisted, pendingOutbound];
    }
    return persisted;
  }, [phoneTasks, pendingOutbound]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [threadMessages.length, isSending]);

  const sendMessage = useCallback(
    async (textBody: string) => {
      const trimmedText = textBody.trim();
      const trimmedPhone = userPhone.trim() || DEFAULT_USER_PHONE;
      if (!trimmedText || isSending) return;

      setSendError(null);
      setDraft("");
      setIsSending(true);
      setPendingOutbound({
        id: `optimistic-${Date.now()}`,
        sender: "user",
        text: trimmedText,
        timestamp: new Date().toISOString(),
      });

      try {
        await simulateSms({ from: trimmedPhone, text: trimmedText });
        await pollTasks();
      } catch (err) {
        setSendError(err instanceof Error ? err.message : "Failed to deliver simulated SMS");
      } finally {
        setPendingOutbound(null);
        setIsSending(false);
      }
    },
    [isSending, pollTasks, userPhone],
  );

  function handleFormSubmit(e: FormEvent) {
    e.preventDefault();
    void sendMessage(draft);
  }

  const handleClearRuns = useCallback(async () => {
    setIsClearing(true);
    setSendError(null);
    try {
      await clearTasks();
      setAllTasks([]);
      setPendingOutbound(null);
      await pollTasks();
    } catch (err) {
      setSendError(err instanceof Error ? err.message : "Failed to clear runs");
    } finally {
      setIsClearing(false);
    }
  }, [pollTasks]);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      {/* Top Bar */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-6 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded border border-slate-900 bg-slate-900 text-white">
              <Smartphone className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-slate-900">
                SMS Simulator
              </h1>
              <p className="text-xs text-slate-500">
                Simulated mobile thread with Telnyx Errand Agent
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-1.5 rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs">
              <Phone className="h-3.5 w-3.5 text-slate-500" />
              <label htmlFor="sim-user-phone" className="text-slate-500">
                You:
              </label>
              <input
                id="sim-user-phone"
                type="tel"
                value={userPhone}
                onChange={(e) => setUserPhone(e.target.value)}
                className="w-32 bg-transparent font-mono text-xs font-medium text-slate-900 focus:outline-none"
              />
            </div>

            <button
              type="button"
              onClick={() => void handleClearRuns()}
              disabled={isClearing || isSending}
              aria-label="Clear all runs"
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
              {isClearing ? "Clearing..." : "Clear Runs"}
            </button>

            <Link
              to="/"
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-300 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Live Dashboard
            </Link>

            <Link
              to="/book"
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-300 hover:bg-slate-50"
            >
              Demo Portal (/book)
              <ExternalLink className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      {/* Centered Mobile SMS Thread */}
      <main className="mx-auto flex w-full max-w-lg flex-1 flex-col px-4 py-6">
        <div className="flex flex-1 flex-col overflow-hidden rounded-xl border border-slate-300 bg-white">
          {/* Mobile Contact Header */}
          <div className="flex items-center justify-between gap-3 border-b border-slate-200 bg-slate-50 px-4 py-3">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-full border border-slate-900 bg-slate-900 font-mono text-xs font-semibold text-white">
                EA
              </div>
              <div>
                <p className="text-sm font-semibold text-slate-900">Telnyx Errand Agent</p>
                <p className="font-mono text-[11px] text-slate-500">{AGENT_PHONE}</p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {latestTask ? (
                <TaskStatusBadge status={latestTask.status} />
              ) : (
                <span
                  className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] ${
                    connectionState === "live"
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                      : "border-slate-200 bg-white text-slate-500"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      connectionState === "live" ? "bg-emerald-600" : "bg-slate-400"
                    }`}
                  />
                  {connectionState === "live" ? "READY" : connectionState.toUpperCase()}
                </span>
              )}

              <button
                type="button"
                onClick={() => void pollTasks()}
                aria-label="Refresh thread"
                className="rounded border border-slate-200 bg-white p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-700"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Messages Viewport */}
          <div className="flex-1 space-y-3 overflow-y-auto bg-white px-4 py-5" style={{ minHeight: "420px", maxHeight: "62vh" }}>
            <div className="text-center">
              <span className="inline-block rounded border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-mono text-[10px] text-slate-500">
                SMS Thread · {userPhone} ↔ {AGENT_PHONE}
              </span>
            </div>

            {threadMessages.length === 0 && !isSending ? (
              <div className="flex flex-col items-center justify-center py-14 text-center">
                <p className="text-sm font-medium text-slate-700">No messages yet</p>
                <p className="mt-1 max-w-xs text-xs text-slate-500">
                  Text a travel errand below or click the preset pill to start an automated booking
                  flow.
                </p>
              </div>
            ) : (
              threadMessages.map((msg) => {
                const isUser = msg.sender === "user";
                const agentBubbleClasses =
                  msg.variant === "confirmed"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-950"
                    : msg.variant === "approval"
                      ? "border-amber-200 bg-amber-50 text-slate-900"
                      : msg.variant === "error"
                        ? "border-rose-200 bg-rose-50 text-rose-900"
                        : "border-slate-200 bg-slate-50 text-slate-900";

                return (
                  <div
                    key={msg.id}
                    className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                  >
                    <div
                      className={`max-w-[85%] rounded-2xl border px-3.5 py-2.5 text-xs leading-relaxed ${
                        isUser
                          ? "rounded-br-sm border-blue-700 bg-blue-700 text-white"
                          : `rounded-bl-sm ${agentBubbleClasses}`
                      }`}
                    >
                      {msg.confirmationCode && (
                        <div className="mb-1.5 inline-flex items-center gap-1 rounded border border-emerald-300 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-800">
                          <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                          {msg.confirmationCode}
                        </div>
                      )}
                      <p className="whitespace-pre-wrap">{msg.text}</p>
                    </div>
                    <span className="mt-1 px-1 font-mono text-[10px] text-slate-400">
                      {isUser ? "You" : "Errand Agent"} · {formatTimestamp(msg.timestamp)}
                    </span>
                  </div>
                );
              })
            )}

            {/* In-flight Agent Activity Bubble */}
            {isSending && (
              <div className="flex flex-col items-start">
                <div className="inline-flex items-center gap-2 rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-blue-600" />
                  Telnyx Errand Agent is processing your request...
                </div>
              </div>
            )}

            <div ref={threadEndRef} />
          </div>

          {/* Quick Replies & Preset Strip */}
          <div className="space-y-2 border-t border-slate-200 bg-slate-50 px-4 py-3">
            {awaitingApprovalTask && (
              <div className="flex items-center justify-between gap-2 rounded border border-amber-200 bg-amber-50 px-3 py-2">
                <span className="text-xs font-medium text-amber-900">
                  Awaiting confirmation — quick reply:
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isSending}
                    onClick={() => void sendMessage("YES")}
                    className="rounded-full border border-emerald-700 bg-emerald-700 px-3.5 py-1 font-mono text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-50"
                  >
                    YES
                  </button>
                  <button
                    type="button"
                    disabled={isSending}
                    onClick={() => void sendMessage("NO")}
                    className="rounded-full border border-rose-700 bg-white px-3.5 py-1 font-mono text-xs font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                  >
                    NO
                  </button>
                </div>
              </div>
            )}

            <button
              type="button"
              disabled={isSending}
              onClick={() => setDraft(PRESET_MESSAGE)}
              title={PRESET_MESSAGE}
              className="block w-full truncate rounded-full border border-slate-200 bg-white px-3 py-1.5 text-left text-[11px] text-slate-600 hover:border-slate-300 hover:bg-slate-100 disabled:opacity-50"
            >
              <span className="font-semibold text-slate-800">Preset:</span> {PRESET_MESSAGE}
            </button>

            {sendError && (
              <p
                role="alert"
                className="rounded border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] text-rose-800"
              >
                {sendError}
              </p>
            )}
          </div>

          {/* Message Composer */}
          <form
            onSubmit={handleFormSubmit}
            className="flex items-center gap-2 border-t border-slate-200 bg-white px-3 py-3"
          >
            <input
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              disabled={isSending}
              placeholder={
                awaitingApprovalTask
                  ? "Reply YES to submit or NO to stop..."
                  : "Text an errand to +13802595380..."
              }
              aria-label="SMS message"
              className="flex-1 rounded-full border border-slate-300 bg-slate-50 px-4 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={isSending || !draft.trim()}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-900 bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}

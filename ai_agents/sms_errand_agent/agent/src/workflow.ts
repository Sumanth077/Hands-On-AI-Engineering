import type { ErrandTask, TaskEvent } from "@shared/task";
import { BrowserController } from "./browser/session.ts";
import { resolveAgentConfig, type AgentBindings, type ResolvedAgentConfig } from "./env.ts";
import {
  formatApprovalPromptSms,
  formatCancellationSms,
  formatCompletionSms,
  formatFailureSms,
  parseApprovalReply,
  parseErrandIntent,
  sendOutboundSms,
} from "./messaging/sms.ts";
import {
  addInferenceUsage,
  addSmsUsage,
  createInitialCost,
  estimateSmsSegments,
  resolvePricingRates,
  setBrowserUsage,
} from "./pricing/cost.ts";
import { TaskStore } from "./storage/tasks.ts";

export interface InboundSmsInput {
  from: string;
  to?: string;
  text: string;
  telnyxMessageId?: string;
  messagingProfileId?: string;
  conversationId?: string;
  /** When true, skips real outbound Telnyx SMS delivery and logs the message instead. */
  simulationMode?: boolean;
  /**
   * Optional test flag for `POST /api/simulate-sms`: forces Phase B (`YES` approval)
   * to treat the existing browser session as idle-expired and execute the 5-minute replay path.
   */
  forceSessionExpired?: boolean;
  /**
   * When true, the caller (e.g. `ErrandAgent.process` with `via`) will send the returned
   * `replyText` over the ACP channel itself, so the workflow only logs/accounts for it.
   */
  replyHandledByCaller?: boolean;
}

export interface InboundSmsResult {
  task: ErrandTask;
  replyText: string;
  simulated: boolean;
}

export interface WorkflowCallbacks {
  onTaskUpdated?: (task: ErrandTask) => Promise<void> | void;
}

function makeEvent(type: TaskEvent["type"], message: string): TaskEvent {
  return {
    id: `evt-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`,
    timestamp: new Date().toISOString(),
    type,
    message,
  };
}

function updateElapsed(task: ErrandTask): ErrandTask {
  const nowIso = new Date().toISOString();
  const startedMs = Date.parse(task.createdAt);
  const elapsedMs = Number.isFinite(startedMs) ? Math.max(0, Date.now() - startedMs) : task.elapsedMs;
  return {
    ...task,
    updatedAt: nowIso,
    elapsedMs,
  };
}

/**
 * Shared Errand Agent state machine used by both `ErrandAgent` (Telnyx ACP Durable Actor)
 * and `POST /api/simulate-sms` so live SMS webhooks and local simulations run identically.
 */
export class ErrandWorkflow {
  private readonly env: AgentBindings | undefined;
  private readonly config;
  private readonly rates;
  private readonly store: TaskStore;
  private readonly browser: BrowserController;

  constructor(env?: AgentBindings, store?: TaskStore, resolvedConfig?: ResolvedAgentConfig) {
    this.env = env;
    this.config = resolvedConfig ?? resolveAgentConfig(env);
    this.rates = resolvePricingRates(env);
    this.store = store ?? new TaskStore(env, this.config);
    this.browser = new BrowserController(this.config, env?.TELNYX);
  }

  private async persist(task: ErrandTask, callbacks?: WorkflowCallbacks): Promise<ErrandTask> {
    const stamped = updateElapsed(task);
    await this.store.save(stamped);
    if (callbacks?.onTaskUpdated) {
      await callbacks.onTaskUpdated(stamped);
    }
    return stamped;
  }

  private async dispatchReply(
    to: string,
    text: string,
    input: InboundSmsInput,
  ): Promise<{ messageId: string; segments: number; simulated: boolean }> {
    const segments = estimateSmsSegments(text);
    if (input.replyHandledByCaller) {
      return {
        messageId: `acp-channel-${Date.now()}`,
        segments,
        simulated: Boolean(input.simulationMode),
      };
    }

    const result = await sendOutboundSms({
      to,
      text,
      from: input.to ?? this.config.fromNumber,
      messagingProfileId: input.messagingProfileId ?? this.config.messagingProfileId,
      apiKey: this.config.telnyxApiKey,
      apiBaseUrl: this.config.telnyxApiBaseUrl,
      telnyxClient: this.env?.TELNYX,
      simulationMode: input.simulationMode,
    });

    return {
      messageId: result.messageId,
      segments: result.segments,
      simulated: result.simulated,
    };
  }

  async handleInboundSms(
    input: InboundSmsInput,
    callbacks?: WorkflowCallbacks,
  ): Promise<InboundSmsResult> {
    const pendingTask = await this.store.findPendingApprovalByPhone(input.from);
    const approvalDecision = pendingTask ? parseApprovalReply(input.text) : null;

    if (pendingTask && approvalDecision) {
      return this.handleApprovalDecision(pendingTask, approvalDecision, input, callbacks);
    }

    return this.handleNewErrand(input, callbacks);
  }

  private async handleNewErrand(
    input: InboundSmsInput,
    callbacks?: WorkflowCallbacks,
  ): Promise<InboundSmsResult> {
    const nowIso = new Date().toISOString();
    const taskId = `errand-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`;
    const inboundSegments = estimateSmsSegments(input.text);

    let cost = createInitialCost(this.config.inferenceModel, this.rates);
    cost = addSmsUsage(cost, "inbound", inboundSegments, this.rates);

    let task: ErrandTask = {
      id: taskId,
      conversationId: input.conversationId ?? `conv-${input.from}`,
      status: "RECEIVED",
      incomingSms: {
        telnyxMessageId: input.telnyxMessageId ?? `msg-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`,
        messagingProfileId: input.messagingProfileId ?? this.config.messagingProfileId,
        from: input.from,
        to: input.to ?? this.config.fromNumber ?? "+18885550100",
        text: input.text,
        receivedAt: nowIso,
      },
      screenshots: [],
      approval: {
        status: "NOT_REQUESTED",
      },
      events: [makeEvent("sms_received", `Inbound SMS received from ${input.from}.`)],
      createdAt: nowIso,
      updatedAt: nowIso,
      elapsedMs: 0,
      cost,
    };

    task = await this.persist(task, callbacks);

    try {
      // 1. Parse errand intent (Telnyx Inference via /v2/ai/openai/chat/completions with deterministic fallback)
      const parsed = await parseErrandIntent(input.text, this.config, this.env?.TELNYX);
      task = {
        ...task,
        status: "BROWSING",
        parsedIntent: parsed.intent,
        cost: addInferenceUsage(task.cost, parsed.usage, this.rates),
        events: [
          ...task.events,
          makeEvent(
            "intent_parsed",
            `Parsed ${parsed.intent.category} request (${parsed.intent.origin ? `${parsed.intent.origin} → ` : ""}${parsed.intent.destination}, refundableOnly=${Boolean(parsed.intent.refundableOnly)}) via ${parsed.source}.`,
          ),
        ],
      };
      task = await this.persist(task, callbacks);

      // 2. Phase A: Drive Telnyx Agent Browser up to Step 3 Final Review and PAUSE
      const prep = await this.browser.prepareBooking({
        intent: parsed.intent,
        fromPhone: input.from,
        travelerHint: parsed.travelerHint,
      });

      const promptText = formatApprovalPromptSms(prep.selectedOption);
      const outbound = await this.dispatchReply(input.from, promptText, input);

      let updatedCost = setBrowserUsage(
        task.cost,
        1,
        prep.browserSession.activeDurationMs,
        this.rates,
      );
      updatedCost = addSmsUsage(updatedCost, "outbound", outbound.segments, this.rates);

      task = {
        ...task,
        status: "AWAITING_APPROVAL",
        selectedOption: prep.selectedOption,
        formData: prep.formData,
        browserSession: prep.browserSession,
        screenshots: [...task.screenshots, ...prep.screenshots],
        approval: {
          status: "PENDING",
          requestedAt: new Date().toISOString(),
          promptSmsId: outbound.messageId,
          promptText,
        },
        events: [
          ...task.events,
          ...prep.events,
          makeEvent("approval_requested", `Sent outbound SMS prompt to ${input.from} requesting YES/NO.`),
        ],
        cost: updatedCost,
      };
      task = await this.persist(task, callbacks);

      return {
        task,
        replyText: promptText,
        simulated: outbound.simulated || prep.simulated,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const failSms = formatFailureSms(message);
      const outbound = await this.dispatchReply(input.from, failSms, input).catch(() => ({
        messageId: `err-sms-${Date.now()}`,
        segments: 1,
        simulated: true,
      }));

      task = {
        ...task,
        status: "FAILED",
        completedAt: new Date().toISOString(),
        cost: addSmsUsage(task.cost, "outbound", outbound.segments, this.rates),
        error: {
          code: "ERRAND_PREPARATION_FAILED",
          message,
          at: new Date().toISOString(),
        },
        events: [...task.events, makeEvent("error", `Errand preparation failed: ${message}`)],
      };
      task = await this.persist(task, callbacks);

      return {
        task,
        replyText: failSms,
        simulated: outbound.simulated,
      };
    }
  }

  private async handleApprovalDecision(
    existingTask: ErrandTask,
    decision: "APPROVED" | "REJECTED",
    input: InboundSmsInput,
    callbacks?: WorkflowCallbacks,
  ): Promise<InboundSmsResult> {
    const replySegments = estimateSmsSegments(input.text);
    const respondedAt = new Date().toISOString();

    let task: ErrandTask = {
      ...existingTask,
      cost: addSmsUsage(existingTask.cost, "inbound", replySegments, this.rates),
      approval: {
        ...existingTask.approval,
        status: decision,
        respondedAt,
        replySmsId: input.telnyxMessageId ?? `reply-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`,
        replyText: input.text.trim(),
      },
      events: [
        ...existingTask.events,
        makeEvent("approval_received", `User replied "${input.text.trim()}" (${decision}).`),
      ],
    };

    if (decision === "REJECTED") {
      const cancelResult = await this.browser.cancelBooking(task);
      const replyText = formatCancellationSms(task.selectedOption);
      const outbound = await this.dispatchReply(input.from, replyText, input);

      task = {
        ...task,
        status: "CANCELLED",
        completedAt: new Date().toISOString(),
        browserSession: cancelResult.browserSession ?? task.browserSession,
        events: [...task.events, ...cancelResult.events],
        cost: addSmsUsage(task.cost, "outbound", outbound.segments, this.rates),
      };
      task = await this.persist(task, callbacks);

      return {
        task,
        replyText,
        simulated: outbound.simulated,
      };
    }

    // APPROVED -> Transition to BROWSING while submitting (or replaying after 5m idle timeout)
    task = {
      ...task,
      status: "BROWSING",
    };
    task = await this.persist(task, callbacks);

    try {
      const finalized = await this.browser.finalizeBooking(task, {
        forceSessionExpired: input.forceSessionExpired,
      });

      const replyText = formatCompletionSms(task.selectedOption!, finalized.confirmation);
      const outbound = await this.dispatchReply(input.from, replyText, input);

      const sessionCount = 1 + finalized.browserSession.replayCount;
      let updatedCost = setBrowserUsage(
        task.cost,
        sessionCount,
        finalized.browserSession.activeDurationMs,
        this.rates,
      );
      updatedCost = addSmsUsage(updatedCost, "outbound", outbound.segments, this.rates);

      task = {
        ...task,
        status: "COMPLETED",
        completedAt: new Date().toISOString(),
        browserSession: finalized.browserSession,
        confirmation: finalized.confirmation,
        screenshots: [...task.screenshots, ...finalized.screenshots],
        events: [...task.events, ...finalized.events],
        cost: updatedCost,
      };
      task = await this.persist(task, callbacks);

      return {
        task,
        replyText,
        simulated: outbound.simulated || finalized.simulated,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const failSms = formatFailureSms(message);
      const outbound = await this.dispatchReply(input.from, failSms, input).catch(() => ({
        messageId: `err-sms-${Date.now()}`,
        segments: 1,
        simulated: true,
      }));

      task = {
        ...task,
        status: "FAILED",
        completedAt: new Date().toISOString(),
        cost: addSmsUsage(task.cost, "outbound", outbound.segments, this.rates),
        error: {
          code: "BOOKING_SUBMISSION_FAILED",
          message,
          at: new Date().toISOString(),
        },
        events: [...task.events, makeEvent("error", `Booking submission failed: ${message}`)],
      };
      task = await this.persist(task, callbacks);

      return {
        task,
        replyText: failSms,
        simulated: outbound.simulated,
      };
    }
  }
}

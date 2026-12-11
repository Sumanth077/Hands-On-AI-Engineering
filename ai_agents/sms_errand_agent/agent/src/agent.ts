import { Agent, rpc, type Claim } from "@telnyx/edge-runtime";
import { AgentHttpServer } from "@telnyx/edge-runtime/agent-http";
import type { ErrandTask } from "@shared/task";
import { handleApiRequest } from "./api/routes.ts";
import { resolveAgentConfigAsync, type AgentBindings, type ResolvedAgentConfig } from "./env.ts";
import { TaskStore } from "./storage/tasks.ts";
import { ErrandWorkflow } from "./workflow.ts";

// The durable Telnyx Agent Control Plane actor (`kind: "code"`).
// `telnyx-acp deploy` writes the manifest and mount entry that wire this class.
//
// `receive`, `receiveVia`, `run`, `fetch`, and `authorize` preserve the contract
// relied on by `telnyx-acp invoke`, `chat`, `add phone`, and messaging webhooks.

/** Durable actor state persisted alongside the cross-actor TaskStore. */
type State = {
  from?: string;
  lastRunId?: string;
  lastReply?: string;
  at?: number;
  activeTaskId?: string;
  activeTaskStatus?: ErrandTask["status"];
  activeTaskSnapshot?: ErrandTask;
  /** Each run's status by id, what `run` answers: "accepted" | "completed". */
  runs?: Record<string, string>;
  /** The runs whose reply went out on its channel, newest last; `add phone --test` checks this. */
  deliveredRuns?: string[];
  /** Why a run's reply could not go out, by run id. */
  deliveryErrors?: Record<string, { message: string; final: boolean }>;
  /** Each recent run's inbound message, newest last. */
  runInputs?: { runId: string; text: string }[];
};

/** Where a reply goes when the message came in on a channel: passed to `receiveVia`. */
type ReplyVia =
  | { kind: "messaging"; profileId: string; from: string; to: string }
  | { kind: "email"; inboxId: string; messageId: string; from: string };

export class ErrandAgent extends Agent<AgentBindings, State> {
  private door: AgentHttpServer<State> | undefined;

  private async resolveConfig(): Promise<ResolvedAgentConfig> {
    return resolveAgentConfigAsync(this.env);
  }

  private async createStore(config?: ResolvedAgentConfig): Promise<TaskStore> {
    const resolved = config ?? (await this.resolveConfig());
    return new TaskStore(this.env, resolved);
  }

  private async createWorkflow(
    store?: TaskStore,
    config?: ResolvedAgentConfig,
  ): Promise<ErrandWorkflow> {
    const resolved = config ?? (await this.resolveConfig());
    const taskStore = store ?? new TaskStore(this.env, resolved);
    return new ErrandWorkflow(this.env, taskStore, resolved);
  }

  /**
   * Serves custom CORS-enabled dashboard & simulation endpoints via Telnyx Edge Compute's
   * forwarded actor paths (`GET /agents/<name>/<conv>?api=tasks`, `GET ...?api=task&id=...`,
   * `POST .../rpc/tasks`, `POST .../rpc/task`, `POST .../rpc/simulate-sms`) as well as
   * standalone `/api/*` paths, delegating all other requests to `AgentHttpServer`.
   */
  override async fetch(req: Request): Promise<Response> {
    const config = await this.resolveConfig();
    const store = await this.createStore(config);
    const apiResponse = await handleApiRequest(req, {
      env: this.env,
      config,
      store,
      callbacks: {
        onTaskUpdated: async (task) => {
          await this.syncActorTaskSnapshot(task);
        },
        onTasksCleared: async () => {
          await this.clearActorTaskSnapshot();
        },
      },
    });
    if (apiResponse) return apiResponse;

    return (this.door ??= new AgentHttpServer<State>(this.connectionEngine)).fetch(req);
  }

  /**
   * Authorizes read streams and `@rpc` methods on the agent connection surface.
   */
  protected override authorize(): readonly Claim[] {
    return ["read", "rpc"];
  }

  /** One inbound message from `invoke`, `chat`, or the web surface. */
  @rpc({ description: "Deliver one inbound message; the reply is produced off the request path" })
  async receive(
    text: string,
    from?: string,
    key?: string,
  ): Promise<{ runId: string; duplicate: boolean }> {
    return this.admit(text, from, key);
  }

  /** Inbound message arriving on a Telnyx Messaging (SMS) or Email channel. */
  async receiveVia(
    text: string,
    from: string,
    key: string,
    via: ReplyVia,
  ): Promise<{ runId: string; duplicate: boolean }> {
    return this.admit(text, from, key, via);
  }

  /** One run's status, which `telnyx-acp invoke` polls until completed. */
  @rpc({ description: "One run's status" })
  async run(runId: string): Promise<{ id: string; status: string } | undefined> {
    const status = (await this.getState()).runs?.[runId];
    return status === undefined ? undefined : { id: runId, status };
  }

  /** RPC helper exposing the shared task list for `telnyx-acp rpc`. */
  @rpc({ description: "List all persisted errand tasks" })
  async listTasks(): Promise<{ tasks: ErrandTask[]; total: number }> {
    const store = await this.createStore();
    const tasks = await store.list();
    return { tasks, total: tasks.length };
  }

  /** RPC helper exposing a single task by ID for `telnyx-acp rpc`. */
  @rpc({ description: "Fetch one persisted errand task by ID" })
  async getTask(id: string): Promise<{ task: ErrandTask | null }> {
    const store = await this.createStore();
    const task = await store.get(id);
    return { task };
  }

  /** RPC helper deleting all persisted errand tasks from KV and actor state. */
  @rpc({ description: "Clear all persisted errand tasks from KV and in-memory state" })
  async clearTasks(): Promise<{ cleared: boolean; deletedCount: number }> {
    const store = await this.createStore();
    const { deletedCount } = await store.clear();
    await this.clearActorTaskSnapshot();
    return { cleared: true, deletedCount };
  }

  /** RPC helper simulating an inbound SMS errand or YES/NO reply. */
  @rpc({ description: "Simulate an inbound SMS errand or YES/NO reply" })
  async simulateSms(payload: {
    from: string;
    text: string;
    forceSessionExpired?: boolean;
  }): Promise<{ task: ErrandTask; replyText: string; simulated: boolean }> {
    const config = await this.resolveConfig();
    const store = await this.createStore(config);
    const workflow = await this.createWorkflow(store, config);
    const result = await workflow.handleInboundSms(
      {
        from: payload.from,
        text: payload.text,
        simulationMode: true,
        forceSessionExpired: payload.forceSessionExpired,
      },
      {
        onTaskUpdated: async (task) => {
          await this.syncActorTaskSnapshot(task);
        },
      },
    );
    return { task: result.task, replyText: result.replyText, simulated: true };
  }

  private async admit(
    text: string,
    from: string | undefined,
    key: string | undefined,
    via?: ReplyVia,
  ): Promise<{ runId: string; duplicate: boolean }> {
    const runId = key === undefined ? `run-${Date.now()}-${crypto.randomUUID()}` : `run-${key}`;
    const state = await this.getState();
    if (state.runs?.[runId] !== undefined) return { runId, duplicate: true };

    const inputs = [...(state.runInputs ?? []), { runId, text }].slice(-20);
    await this.setState({
      ...(from === undefined ? {} : { from }),
      runs: { [runId]: "accepted" },
      runInputs: inputs,
    });
    await this.messages.add("user", text);
    await this.queue("process", { runId, text, from, via });
    return { runId, duplicate: false };
  }

  /**
   * Background turn: runs the ErrandWorkflow state machine (`RECEIVED` -> `BROWSING` ->
   * `AWAITING_APPROVAL` -> `COMPLETED` / `CANCELLED`), persists to Telnyx KV / TaskStore
   * and actor state, and delivers the reply back on the inbound SMS channel.
   */
  async process({
    runId,
    text,
    from,
    via,
  }: {
    runId: string;
    text?: string;
    from?: string;
    via?: ReplyVia;
  }): Promise<void> {
    const state = await this.getState();
    const inboundText = text ?? (await this.messages.last())?.content ?? "";
    const senderPhone =
      via?.kind === "messaging"
        ? via.from
        : (from ?? state.from ?? this.ctx.id ?? "+14155550192");

    const config = await this.resolveConfig();
    const store = await this.createStore(config);
    const workflow = await this.createWorkflow(store, config);

    const result = await workflow.handleInboundSms(
      {
        from: senderPhone,
        to: via?.kind === "messaging" ? via.to : undefined,
        messagingProfileId: via?.kind === "messaging" ? via.profileId : undefined,
        telnyxMessageId: runId,
        conversationId: this.ctx.id,
        text: inboundText,
        // When invoked via a Telnyx channel (`via`), `this.send()` below delivers the SMS
        // through the platform binding and records `deliveredRuns`.
        replyHandledByCaller: Boolean(via),
      },
      {
        onTaskUpdated: async (task) => {
          await this.syncActorTaskSnapshot(task);
        },
      },
    );

    const reply = result.replyText;
    await this.messages.add("assistant", reply);
    await this.setState({
      lastRunId: runId,
      lastReply: reply,
      at: Date.now(),
      runs: { [runId]: "completed" },
      activeTaskId: result.task.id,
      activeTaskStatus: result.task.status,
      activeTaskSnapshot: result.task,
    });

    if (via) {
      await this.send(runId, reply, via);
    }

    await this.schedule(86_400, "nudge", null, { id: "nudge" });
  }

  private async syncActorTaskSnapshot(task: ErrandTask): Promise<void> {
    await this.setState({
      activeTaskId: task.id,
      activeTaskStatus: task.status,
      activeTaskSnapshot: task,
      at: Date.now(),
    });
  }

  private async clearActorTaskSnapshot(): Promise<void> {
    await this.setState({
      activeTaskId: null,
      activeTaskStatus: null,
      activeTaskSnapshot: null,
      at: Date.now(),
    });
  }

  /** Send a run's reply and record delivery in the ledger `add phone --test` checks. */
  private async send(runId: string, reply: string, via: ReplyVia): Promise<void> {
    try {
      await this.deliver(reply, via);
    } catch (err) {
      await this.setState({
        deliveryErrors: {
          [runId]: { message: err instanceof Error ? err.message : String(err), final: true },
        },
      });
      throw err;
    }
    const sent = (await this.getState()).deliveredRuns ?? [];
    await this.setState({ deliveredRuns: [...sent.filter((id) => id !== runId), runId].slice(-50) });
  }

  /** Delivers a reply back out on the channel the inbound message arrived on. */
  protected async deliver(text: string, via: ReplyVia): Promise<void> {
    const telnyx = this.env.TELNYX;
    if (!telnyx) throw new Error("replying on a channel needs the TELNYX binding");
    if (via.kind === "messaging") {
      await telnyx.messages.send({
        from: via.to,
        to: via.from,
        text,
        messaging_profile_id: via.profileId,
      });
    } else {
      await telnyx.post(
        `/email_inboxes/${encodeURIComponent(via.inboxId)}/messages/${encodeURIComponent(via.messageId)}/actions/reply`,
        { body: { text } },
      );
    }
  }

  /** Scheduled follow-up hook retained for ACP lifecycle compatibility. */
  async nudge(): Promise<void> {
    const last = await this.messages.last();
    if (last?.role !== "assistant") return;
  }
}

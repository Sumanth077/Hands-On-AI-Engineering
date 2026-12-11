import type { KvNamespace } from "@telnyx/edge-runtime";
import type { ErrandTask } from "@shared/task";
import { resolveAgentConfig, type AgentBindings, type ResolvedAgentConfig } from "../env.ts";

const INDEX_KEY = "tasks:index";
const TASK_KEY_PREFIX = "task:";
const MAX_INDEX_ENTRIES = 200;

interface BackingStore {
  readonly kind: "kv_binding" | "kv_rest" | "local_file";
  get(key: string): Promise<string | null>;
  put(key: string, value: string): Promise<void>;
  delete(key: string): Promise<void>;
  listKeys?(prefix: string): Promise<string[]>;
}

/** Adapter for Telnyx Edge Compute `KvNamespace` bindings (`env.TASKS_KV`). */
class EdgeKvBindingStore implements BackingStore {
  readonly kind = "kv_binding" as const;
  private readonly kv: KvNamespace;

  constructor(kv: KvNamespace) {
    this.kv = kv;
  }

  async get(key: string): Promise<string | null> {
    return this.kv.get(key, { type: "text" });
  }

  async put(key: string, value: string): Promise<void> {
    await this.kv.put(key, value);
  }

  async delete(key: string): Promise<void> {
    await this.kv.delete(key);
  }

  async listKeys(prefix: string): Promise<string[]> {
    const out: string[] = [];
    let cursor: string | undefined;
    do {
      const page = await this.kv.list({ prefix, cursor, limit: 100 });
      for (const entry of page.keys) {
        out.push(entry.name);
      }
      cursor = page.list_complete ? undefined : page.cursor;
    } while (cursor);
    return out;
  }
}

/** Adapter for the Telnyx KV REST API (`/v2/storage/kvs/{id}/keys/{key}`). */
class TelnyxKvRestStore implements BackingStore {
  readonly kind = "kv_rest" as const;
  private readonly namespaceId: string;
  private readonly apiBaseUrl: string;
  private readonly apiKey: string;

  constructor(namespaceId: string, apiBaseUrl: string, apiKey: string) {
    this.namespaceId = namespaceId;
    this.apiBaseUrl = apiBaseUrl;
    this.apiKey = apiKey;
  }

  private keyUrl(key: string): string {
    return `${this.apiBaseUrl}/storage/kvs/${encodeURIComponent(this.namespaceId)}/keys/${encodeURIComponent(key)}`;
  }

  async get(key: string): Promise<string | null> {
    const res = await fetch(this.keyUrl(key), {
      method: "GET",
      headers: { Authorization: `Bearer ${this.apiKey}` },
    });
    if (res.status === 404) return null;
    if (!res.ok) {
      throw new Error(`Telnyx KV GET ${key} failed (${res.status} ${res.statusText})`);
    }
    const text = await res.text();
    return text.length > 0 ? text : null;
  }

  async put(key: string, value: string): Promise<void> {
    const res = await fetch(this.keyUrl(key), {
      method: "PUT",
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        "Content-Type": "text/plain; charset=utf-8",
      },
      body: value,
    });
    if (!res.ok) {
      throw new Error(`Telnyx KV PUT ${key} failed (${res.status} ${res.statusText})`);
    }
  }

  async delete(key: string): Promise<void> {
    const res = await fetch(this.keyUrl(key), {
      method: "DELETE",
      headers: { Authorization: `Bearer ${this.apiKey}` },
    });
    if (res.status === 404) return;
    if (!res.ok) {
      throw new Error(`Telnyx KV DELETE ${key} failed (${res.status} ${res.statusText})`);
    }
  }

  async listKeys(prefix: string): Promise<string[]> {
    const keysBase = `${this.apiBaseUrl}/storage/kvs/${encodeURIComponent(this.namespaceId)}/keys`;
    const url = `${keysBase}?prefix=${encodeURIComponent(prefix)}&limit=100`;
    try {
      const res = await fetch(url, {
        method: "GET",
        headers: { Authorization: `Bearer ${this.apiKey}` },
      });
      if (!res.ok) return [];
      const payload = (await res.json()) as {
        data?: Array<{ name?: string; key?: string }>;
        keys?: Array<{ name?: string; key?: string } | string>;
      };
      const items = payload.data ?? payload.keys ?? [];
      return items
        .map((item) => (typeof item === "string" ? item : (item.name ?? item.key ?? "")))
        .filter((name): name is string => name.length > 0);
    } catch {
      return [];
    }
  }
}

/**
 * Process-local memory + JSON file fallback for local development when no Telnyx KV
 * binding or namespace is configured. Uses lazy dynamic `node:fs/promises` imports
 * so Edge/WebWorker runtimes without filesystem access still work in memory.
 */
const sharedMemoryFallback = new Map<string, string>();
let localFileLoadedPath: string | null = null;

class LocalFileFallbackStore implements BackingStore {
  readonly kind = "local_file" as const;
  private readonly filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  private async ensureLoaded(): Promise<void> {
    if (localFileLoadedPath === this.filePath) return;
    localFileLoadedPath = this.filePath;
    try {
      const fs = await import("node:fs/promises");
      const raw = await fs.readFile(this.filePath, "utf8");
      const parsed = JSON.parse(raw) as Record<string, string>;
      for (const [k, v] of Object.entries(parsed)) {
        if (typeof v === "string") {
          sharedMemoryFallback.set(k, v);
        }
      }
    } catch {
      // File may not exist yet, or runtime has no filesystem access — continue in memory.
    }
  }

  private async flushToDisk(): Promise<void> {
    try {
      const fs = await import("node:fs/promises");
      const path = await import("node:path");
      const dir = path.dirname(this.filePath);
      await fs.mkdir(dir, { recursive: true });
      const snapshot: Record<string, string> = {};
      for (const [k, v] of sharedMemoryFallback.entries()) {
        snapshot[k] = v;
      }
      await fs.writeFile(this.filePath, JSON.stringify(snapshot, null, 2), "utf8");
    } catch {
      // Non-Node runtimes keep data in process memory.
    }
  }

  async get(key: string): Promise<string | null> {
    await this.ensureLoaded();
    return sharedMemoryFallback.get(key) ?? null;
  }

  async put(key: string, value: string): Promise<void> {
    await this.ensureLoaded();
    sharedMemoryFallback.set(key, value);
    await this.flushToDisk();
  }

  async delete(key: string): Promise<void> {
    await this.ensureLoaded();
    sharedMemoryFallback.delete(key);
    await this.flushToDisk();
  }

  async listKeys(prefix: string): Promise<string[]> {
    await this.ensureLoaded();
    return Array.from(sharedMemoryFallback.keys()).filter((k) => k.startsWith(prefix));
  }
}

/**
 * Cross-actor task store maintaining `tasks:index` (newest-first IDs) and
 * `task:<id>` JSON records across Telnyx KV or local dev storage.
 */
export class TaskStore {
  private readonly backend: BackingStore;

  constructor(env?: AgentBindings, resolvedConfig?: ResolvedAgentConfig) {
    const kvBinding = env?.TASKS_KV ?? env?.ERRAND_TASKS_KV;
    const config = resolvedConfig ?? resolveAgentConfig(env);

    if (kvBinding) {
      this.backend = new EdgeKvBindingStore(kvBinding);
    } else if (config.kvNamespaceId && config.telnyxApiKey) {
      this.backend = new TelnyxKvRestStore(
        config.kvNamespaceId,
        config.telnyxApiBaseUrl,
        config.telnyxApiKey,
      );
    } else {
      this.backend = new LocalFileFallbackStore(config.localTasksFile);
    }
  }

  getBackendKind(): BackingStore["kind"] {
    return this.backend.kind;
  }

  private taskKey(id: string): string {
    return `${TASK_KEY_PREFIX}${id}`;
  }

  private async readIndex(): Promise<string[]> {
    const raw = await this.backend.get(INDEX_KEY);
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed)
        ? parsed.filter((entry): entry is string => typeof entry === "string")
        : [];
    } catch {
      return [];
    }
  }

  private async writeIndex(ids: string[]): Promise<void> {
    await this.backend.put(INDEX_KEY, JSON.stringify(ids.slice(0, MAX_INDEX_ENTRIES)));
  }

  async get(id: string): Promise<ErrandTask | null> {
    const raw = await this.backend.get(this.taskKey(id));
    if (!raw) return null;
    try {
      return JSON.parse(raw) as ErrandTask;
    } catch {
      return null;
    }
  }

  async save(task: ErrandTask): Promise<ErrandTask> {
    const serialized = JSON.stringify(task);
    await this.backend.put(this.taskKey(task.id), serialized);

    const index = await this.readIndex();
    const deduped = [task.id, ...index.filter((existing) => existing !== task.id)];
    await this.writeIndex(deduped);

    return task;
  }

  async list(): Promise<ErrandTask[]> {
    const index = await this.readIndex();
    if (index.length === 0) return [];

    const fetched = await Promise.all(index.map((id) => this.get(id)));
    return fetched
      .filter((task): task is ErrandTask => task !== null)
      .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
  }

  async findPendingApprovalByPhone(fromPhone: string): Promise<ErrandTask | null> {
    const normalized = normalizePhone(fromPhone);
    const tasks = await this.list();
    return (
      tasks.find(
        (task) =>
          task.status === "AWAITING_APPROVAL" &&
          normalizePhone(task.incomingSms.from) === normalized,
      ) ?? null
    );
  }

  /**
   * Deletes all stored errand tasks (`task:*` and `tasks:index`) from the active backend
   * (Telnyx KV or local JSON fallback) as well as process-local in-memory state.
   */
  async clear(): Promise<{ deletedCount: number }> {
    const indexedIds = await this.readIndex();
    const keysToDelete = new Set<string>(indexedIds.map((id) => this.taskKey(id)));

    if (this.backend.listKeys) {
      try {
        const listed = await this.backend.listKeys(TASK_KEY_PREFIX);
        for (const key of listed) {
          keysToDelete.add(key);
        }
      } catch {
        // Fall back to deleting indexed keys if prefix listing is unavailable.
      }
    }

    await Promise.all(Array.from(keysToDelete).map((key) => this.backend.delete(key)));
    await this.backend.delete(INDEX_KEY);

    // Always clear the in-memory fallback map so cached local runs are purged too.
    sharedMemoryFallback.clear();

    return { deletedCount: keysToDelete.size };
  }
}

export function normalizePhone(phone: string): string {
  return phone.trim().replace(/[\s()-]/g, "");
}

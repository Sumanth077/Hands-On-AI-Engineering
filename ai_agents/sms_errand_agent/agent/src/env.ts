import type { Env, KvNamespace } from "@telnyx/edge-runtime";

/** Platform Telnyx client bound as `TELNYX` by `telnyx-acp deploy`. */
export interface TelnyxPlatformClient {
  messages: {
    send(params: Record<string, unknown>): Promise<unknown>;
  };
  get?(path: string, options?: Record<string, unknown>): Promise<unknown>;
  post(path: string, options?: { body?: Record<string, unknown> }): Promise<unknown>;
  delete?(path: string, options?: Record<string, unknown>): Promise<unknown>;
}

/** Telnyx Edge Compute Secrets binding (`await env.SECRETS.get(name)`). */
export interface EdgeSecretsBinding {
  get(name: string): Promise<string | null | undefined>;
}

/**
 * Runtime bindings & environment variables available to `ErrandAgent`
 * on Telnyx Edge Compute or local Node development.
 */
export interface AgentBindings extends Env {
  TELNYX?: TelnyxPlatformClient;
  SECRETS?: EdgeSecretsBinding;
  TASKS_KV?: KvNamespace;
  ERRAND_TASKS_KV?: KvNamespace;

  TELNYX_API_KEY?: string;
  TELNYX_API_BASE_URL?: string;
  TELNYX_KV_NAMESPACE_ID?: string;
  TELNYX_MESSAGING_PROFILE_ID?: string;
  TELNYX_FROM_NUMBER?: string;
  TELNYX_PHONE_NUMBER?: string;
  TELNYX_INFERENCE_MODEL?: string;

  PORTAL_BASE_URL?: string;
  BOOKING_PORTAL_URL?: string;
  ALLOWED_BROWSER_DOMAINS?: string;
  ALLOWED_ORIGIN?: string;
  BROWSER_SIMULATION_MODE?: string;

  TRAVELER_FIRST_NAME?: string;
  TRAVELER_LAST_NAME?: string;
  TRAVELER_EMAIL?: string;
  TRAVELER_PHONE?: string;
  TRAVELER_PAYMENT_METHOD?: string;

  COST_SMS_UNIT_USD?: string;
  COST_INFERENCE_PROMPT_PER_1M_USD?: string;
  COST_INFERENCE_COMPLETION_PER_1M_USD?: string;
  COST_BROWSER_PER_MINUTE_USD?: string;

  LOCAL_TASKS_FILE?: string;
}

export interface ResolvedAgentConfig {
  telnyxApiKey?: string;
  telnyxApiBaseUrl: string;
  kvNamespaceId?: string;
  messagingProfileId?: string;
  fromNumber?: string;
  inferenceModel: string;
  portalBaseUrl: string;
  allowedBrowserDomains: string[];
  allowedOrigin: string;
  browserSimulationMode: "auto" | "force_sim" | "force_live";
  defaultTraveler: {
    firstName: string;
    lastName: string;
    email: string;
    phone?: string;
    paymentMethodLabel: string;
  };
  localTasksFile: string;
}

function readEnvValue(env: AgentBindings | undefined, key: keyof AgentBindings): string | undefined {
  const fromBinding = env?.[key];
  if (typeof fromBinding === "string" && fromBinding.trim().length > 0) {
    return fromBinding.trim();
  }
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const fromProcess = proc?.env?.[key as string];
  if (typeof fromProcess === "string" && fromProcess.trim().length > 0) {
    return fromProcess.trim();
  }
  return undefined;
}

export function stripTrailingSlash(url: string): string {
  return url.replace(/\/+$/, "");
}

export function normalizePortalBaseUrl(raw?: string): string {
  const fallback = "http://localhost:5173";
  if (!raw) return fallback;
  const trimmed = stripTrailingSlash(raw.trim());
  return trimmed.endsWith("/book") ? trimmed.slice(0, -"/book".length) : trimmed;
}

const DEFAULT_TELNYX_API_BASE_URL = "https://api.telnyx.com/v2";

export function normalizeTelnyxApiBaseUrl(raw?: string): string {
  if (!raw) return DEFAULT_TELNYX_API_BASE_URL;
  const trimmed = stripTrailingSlash(raw.trim());
  try {
    const parsed = new URL(trimmed);
    // Reject non-API documentation URLs if misconfigured
    if (parsed.hostname.toLowerCase() === "developers.telnyx.com") {
      return DEFAULT_TELNYX_API_BASE_URL;
    }
    // Edge Compute stamps TELNYX_API_BASE_URL without `/v2` (e.g. `http://localhost:3601`);
    // mirror `@telnyx/edge-runtime`'s `resolveRuntimeEndpoints()` by ensuring `/v2`.
    return trimmed.endsWith("/v2") ? trimmed : `${trimmed}/v2`;
  } catch {
    return DEFAULT_TELNYX_API_BASE_URL;
  }
}

export function extractHostname(url: string): string | null {
  try {
    return new URL(url).hostname;
  } catch {
    return null;
  }
}

export function resolveAgentConfig(env?: AgentBindings): ResolvedAgentConfig {
  return buildConfigFromLookup((key) => readEnvValue(env, key));
}

const SECRET_KEYS: readonly (keyof AgentBindings)[] = [
  "TELNYX_API_KEY",
  "TELNYX_API_BASE_URL",
  "TELNYX_KV_NAMESPACE_ID",
  "TELNYX_MESSAGING_PROFILE_ID",
  "TELNYX_FROM_NUMBER",
  "TELNYX_PHONE_NUMBER",
  "TELNYX_INFERENCE_MODEL",
  "PORTAL_BASE_URL",
  "BOOKING_PORTAL_URL",
  "ALLOWED_BROWSER_DOMAINS",
  "ALLOWED_ORIGIN",
  "BROWSER_SIMULATION_MODE",
  "TRAVELER_FIRST_NAME",
  "TRAVELER_LAST_NAME",
  "TRAVELER_EMAIL",
  "TRAVELER_PHONE",
  "TRAVELER_PAYMENT_METHOD",
];

/**
 * Async config resolver that also reads declared secrets via Telnyx Edge Compute's
 * `env.SECRETS.get(name)` binding (falling back to direct `env` properties and `process.env`).
 */
export async function resolveAgentConfigAsync(env?: AgentBindings): Promise<ResolvedAgentConfig> {
  const secretValues = new Map<keyof AgentBindings, string>();
  const secretsBinding = env?.SECRETS;

  if (secretsBinding && typeof secretsBinding.get === "function") {
    await Promise.all(
      SECRET_KEYS.map(async (key) => {
        if (readEnvValue(env, key)) return;
        try {
          const val = await secretsBinding.get(String(key));
          if (typeof val === "string" && val.trim().length > 0) {
            secretValues.set(key, val.trim());
          }
        } catch {
          // Secret may not be declared on this deployment — ignore cleanly.
        }
      }),
    );
  }

  return buildConfigFromLookup((key) => readEnvValue(env, key) ?? secretValues.get(key));
}

function buildConfigFromLookup(
  get: (key: keyof AgentBindings) => string | undefined,
): ResolvedAgentConfig {
  const rawPortal = get("PORTAL_BASE_URL") ?? get("BOOKING_PORTAL_URL");
  const portalBaseUrl = normalizePortalBaseUrl(rawPortal);

  const domains = new Set<string>();
  const portalHost = extractHostname(portalBaseUrl);
  if (portalHost) domains.add(portalHost);

  const extraDomains = get("ALLOWED_BROWSER_DOMAINS");
  if (extraDomains) {
    for (const entry of extraDomains.split(",")) {
      const cleaned = entry.trim().toLowerCase();
      if (cleaned) domains.add(cleaned);
    }
  }

  const simRaw = get("BROWSER_SIMULATION_MODE")?.toLowerCase();
  const browserSimulationMode: ResolvedAgentConfig["browserSimulationMode"] =
    simRaw === "true" || simRaw === "1"
      ? "force_sim"
      : simRaw === "false" || simRaw === "0"
        ? "force_live"
        : "auto";

  return {
    telnyxApiKey: get("TELNYX_API_KEY"),
    telnyxApiBaseUrl: normalizeTelnyxApiBaseUrl(get("TELNYX_API_BASE_URL")),
    kvNamespaceId: get("TELNYX_KV_NAMESPACE_ID"),
    messagingProfileId: get("TELNYX_MESSAGING_PROFILE_ID"),
    fromNumber: get("TELNYX_FROM_NUMBER") ?? get("TELNYX_PHONE_NUMBER"),
    inferenceModel: get("TELNYX_INFERENCE_MODEL") ?? "meta-llama/Llama-3.3-70B-Instruct",
    portalBaseUrl,
    allowedBrowserDomains: Array.from(domains),
    allowedOrigin: get("ALLOWED_ORIGIN") ?? "*",
    browserSimulationMode,
    defaultTraveler: {
      firstName: get("TRAVELER_FIRST_NAME") ?? "Alex",
      lastName: get("TRAVELER_LAST_NAME") ?? "Rivera",
      email: get("TRAVELER_EMAIL") ?? "alex@acme.io",
      phone: get("TRAVELER_PHONE"),
      paymentMethodLabel: get("TRAVELER_PAYMENT_METHOD") ?? "Corporate Virtual Card •••• 4242",
    },
    localTasksFile: get("LOCAL_TASKS_FILE") ?? ".data/tasks.json",
  };
}

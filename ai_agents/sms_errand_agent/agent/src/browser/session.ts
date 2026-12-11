import type {
  BookingConfirmation,
  BookingFormData,
  BookingOption,
  BrowserSessionState,
  ErrandTask,
  ParsedErrandIntent,
  TaskEvent,
  TaskScreenshot,
} from "@shared/task";
import type { ResolvedAgentConfig, TelnyxPlatformClient } from "../env.ts";
import type { TravelerHint } from "../messaging/sms.ts";

/** Telnyx Agent Browser idle timeout window (5 minutes). */
export const BROWSER_IDLE_TIMEOUT_MS = 5 * 60 * 1000;
const BROWSER_LIFETIME_SECS = 900;
const BROWSER_READY_POLL_MS = 1500;

interface BrowserSessionApiRecord {
  id: string;
  status: string;
  failure_reason?: string;
  cdp_url?: string;
}

interface BrowserObservation {
  observation_id?: string;
  url?: string;
  title?: string;
  tree?: string;
  refs?: Record<string, { role?: string; name?: string }>;
}

interface BrowserActionResponse {
  data?: {
    id?: string;
    status?: string;
    error?: { code?: string; message?: string };
    result?: {
      observation?: BrowserObservation;
      artifact?: { artifact_id?: string };
      artifact_id?: string;
    };
    text?: string;
    content?: string;
    url?: string;
    artifact_url?: string;
    image_url?: string;
    base64?: string;
    image_base64?: string;
    screenshot?: string;
  };
  url?: string;
  base64?: string;
  screenshot?: string;
}

export interface PrepareBookingResult {
  selectedOption: BookingOption;
  formData: BookingFormData;
  browserSession: BrowserSessionState;
  screenshots: TaskScreenshot[];
  events: TaskEvent[];
  simulated: boolean;
}

export interface FinalizeBookingResult {
  browserSession: BrowserSessionState;
  confirmation: BookingConfirmation;
  screenshots: TaskScreenshot[];
  events: TaskEvent[];
  replayed: boolean;
  simulated: boolean;
}

export interface CancelBookingResult {
  browserSession?: BrowserSessionState;
  events: TaskEvent[];
}

interface CatalogReferenceItem extends BookingOption {
  originCode?: string;
  originCity?: string;
  destinationCode: string;
  destinationCity: string;
  searchAliases: string[];
}

/**
 * Mirrors the deterministic Horizon Stays & Flights inventory (`/book`) so the controller
 * can pick the cheapest matching option deterministically and validate portal selections.
 */
const HORIZON_CATALOG: readonly CatalogReferenceItem[] = [
  {
    id: "flt-sfo-jfk-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-402 · SFO → JFK",
    subtitle: "San Francisco to New York (JFK) · Main Cabin Flex",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "JFK",
    destinationCity: "New York",
    searchAliases: ["sfo", "san francisco", "jfk", "nyc", "new york", "manhattan"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 2 hours before departure.",
    priceUsd: 420,
    currency: "USD",
    details: { "Flight Number": "HA-402", Route: "SFO → JFK (Nonstop)", Cabin: "Main Cabin Flex" },
  },
  {
    id: "flt-sfo-jfk-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-118 · SFO → JFK",
    subtitle: "San Francisco to New York (JFK) · Basic Economy",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "JFK",
    destinationCity: "New York",
    searchAliases: ["sfo", "san francisco", "jfk", "nyc", "new york", "manhattan"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No refunds or changes after 24 hours.",
    priceUsd: 299,
    currency: "USD",
    details: { "Flight Number": "HA-118", Route: "SFO → JFK (Nonstop)", Cabin: "Basic Economy" },
  },
  {
    id: "flt-sfo-aus-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-214 · SFO → AUS",
    subtitle: "San Francisco to Austin (AUS) · Main Cabin Flex",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["sfo", "san francisco", "aus", "austin", "texas"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Full cash refund anytime before boarding.",
    priceUsd: 315,
    currency: "USD",
    details: { "Flight Number": "HA-214", Route: "SFO → AUS (Nonstop)", Cabin: "Main Cabin Flex" },
  },
  {
    id: "flt-sfo-aus-saver",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-209 · SFO → AUS",
    subtitle: "San Francisco to Austin (AUS) · Economy Saver",
    originCode: "SFO",
    originCity: "San Francisco",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["sfo", "san francisco", "aus", "austin", "texas"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Credit only minus $75 change fee.",
    priceUsd: 219,
    currency: "USD",
    details: { "Flight Number": "HA-209", Route: "SFO → AUS (Nonstop)", Cabin: "Economy Saver" },
  },
  {
    id: "flt-ord-mia-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-550 · ORD → MIA",
    subtitle: "Chicago to Miami (MIA) · Main Cabin Flex",
    originCode: "ORD",
    originCity: "Chicago",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["ord", "chicago", "mia", "miami", "florida"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 2 hours before departure.",
    priceUsd: 340,
    currency: "USD",
    details: { "Flight Number": "HA-550", Route: "ORD → MIA (Nonstop)", Cabin: "Main Cabin Flex" },
  },
  {
    id: "flt-ord-mia-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-541 · ORD → MIA",
    subtitle: "Chicago to Miami (MIA) · Basic Economy",
    originCode: "ORD",
    originCity: "Chicago",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["ord", "chicago", "mia", "miami", "florida"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No cancellations or seat selection.",
    priceUsd: 199,
    currency: "USD",
    details: { "Flight Number": "HA-541", Route: "ORD → MIA (Nonstop)", Cabin: "Basic Economy" },
  },
  {
    id: "flt-lax-sea-flex",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-712 · LAX → SEA",
    subtitle: "Los Angeles to Seattle (SEA) · Main Cabin Flex",
    originCode: "LAX",
    originCity: "Los Angeles",
    destinationCode: "SEA",
    destinationCity: "Seattle",
    searchAliases: ["lax", "los angeles", "sea", "seattle", "washington"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation and same-day standby.",
    priceUsd: 250,
    currency: "USD",
    details: { "Flight Number": "HA-712", Route: "LAX → SEA (Nonstop)", Cabin: "Main Cabin Flex" },
  },
  {
    id: "flt-jfk-bos-basic",
    kind: "flight",
    provider: "Horizon Air",
    title: "Horizon Air HA-308 · JFK → BOS",
    subtitle: "New York to Boston (BOS) · Economy Saver",
    originCode: "JFK",
    originCity: "New York",
    destinationCode: "BOS",
    destinationCity: "Boston",
    searchAliases: ["jfk", "nyc", "new york", "bos", "boston"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Fare forfeited on cancellation.",
    priceUsd: 149,
    currency: "USD",
    details: { "Flight Number": "HA-308", Route: "JFK → BOS (Nonstop)", Cabin: "Economy Saver" },
  },
  {
    id: "htl-nyc-midtown-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "The Mercer Row Hotel · Midtown Manhattan",
    subtitle: "New York, NY · Deluxe King Room (Flexible Rate)",
    destinationCode: "NYC",
    destinationCity: "New York",
    searchAliases: ["nyc", "new york", "manhattan", "jfk", "midtown"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation until 6:00 PM day prior to check-in.",
    priceUsd: 310,
    currency: "USD",
    details: { Property: "The Mercer Row Hotel", "Room Type": "Deluxe King Room" },
  },
  {
    id: "htl-nyc-soho-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Canal Street Loft Suites · SoHo",
    subtitle: "New York, NY · Compact Queen Studio (Prepay Saver)",
    destinationCode: "NYC",
    destinationCity: "New York",
    searchAliases: ["nyc", "new york", "manhattan", "jfk", "soho"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Prepaid rate cannot be cancelled or modified.",
    priceUsd: 235,
    currency: "USD",
    details: { Property: "Canal Street Loft Suites", "Room Type": "Compact Queen Studio" },
  },
  {
    id: "htl-aus-downtown-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Congress Avenue Grand · Downtown Austin",
    subtitle: "Austin, TX · Executive King Suite (Flexible Rate)",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["aus", "austin", "texas", "downtown"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 24 hours before arrival.",
    priceUsd: 245,
    currency: "USD",
    details: { Property: "Congress Avenue Grand", "Room Type": "Executive King Suite" },
  },
  {
    id: "htl-aus-east-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Eastside Foundry Inn · Austin",
    subtitle: "Austin, TX · Standard Queen Room (Prepay Saver)",
    destinationCode: "AUS",
    destinationCity: "Austin",
    searchAliases: ["aus", "austin", "texas", "eastside"],
    refundable: false,
    cancellationPolicy: "Non-refundable — Charged immediately at booking.",
    priceUsd: 169,
    currency: "USD",
    details: { Property: "Eastside Foundry Inn", "Room Type": "Standard Queen Room" },
  },
  {
    id: "htl-sfo-embarcadero-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Embarcadero Bayfront Hotel · San Francisco",
    subtitle: "San Francisco, CA · Bay View King (Flexible Rate)",
    destinationCode: "SFO",
    destinationCity: "San Francisco",
    searchAliases: ["sfo", "san francisco", "bay area", "embarcadero"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation until 24 hours prior to check-in.",
    priceUsd: 295,
    currency: "USD",
    details: { Property: "Embarcadero Bayfront Hotel", "Room Type": "Bay View King" },
  },
  {
    id: "htl-chi-loop-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Riverwalk Conservatory Hotel · Chicago Loop",
    subtitle: "Chicago, IL · River View King (Flexible Rate)",
    destinationCode: "ORD",
    destinationCity: "Chicago",
    searchAliases: ["ord", "chi", "chicago", "loop"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Cancel free up to 6:00 PM on arrival day.",
    priceUsd: 240,
    currency: "USD",
    details: { Property: "Riverwalk Conservatory Hotel", "Room Type": "River View King" },
  },
  {
    id: "htl-mia-brickell-flex",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Brickell Harbor Residences · Miami",
    subtitle: "Miami, FL · Corner Balcony King (Flexible Rate)",
    destinationCode: "MIA",
    destinationCity: "Miami",
    searchAliases: ["mia", "miami", "brickell", "florida"],
    refundable: true,
    cancellationPolicy: "100% Refundable — Free cancellation up to 48 hours before arrival.",
    priceUsd: 280,
    currency: "USD",
    details: { Property: "Brickell Harbor Residences", "Room Type": "Corner Balcony King" },
  },
  {
    id: "htl-sea-belltown-nonref",
    kind: "hotel",
    provider: "Horizon Stays",
    title: "Belltown Cedar Hotel · Seattle",
    subtitle: "Seattle, WA · Urban Queen Room (Prepay Saver)",
    destinationCode: "SEA",
    destinationCity: "Seattle",
    searchAliases: ["sea", "seattle", "belltown", "washington"],
    refundable: false,
    cancellationPolicy: "Non-refundable — No changes or cancellations permitted.",
    priceUsd: 184,
    currency: "USD",
    details: { Property: "Belltown Cedar Hotel", "Room Type": "Urban Queen Room" },
  },
];

function makeEvent(type: TaskEvent["type"], message: string): TaskEvent {
  return {
    id: `evt-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`,
    timestamp: new Date().toISOString(),
    type,
    message,
  };
}

function generateDeterministicCode(optionId: string, email: string, startDate: string): string {
  const seed = `${optionId}|${email.trim().toLowerCase()}|${startDate}`;
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const numeric = (Math.abs(hash) % 900000) + 100000;
  return `HRZ-${numeric}`;
}

function selectCheapestMatchingOption(intent: ParsedErrandIntent): BookingOption {
  const kind: "flight" | "hotel" = intent.category === "hotel" ? "hotel" : "flight";
  const originQ = (intent.origin ?? "").trim().toLowerCase();
  const destQ = (intent.destination ?? "").trim().toLowerCase();

  let candidates = HORIZON_CATALOG.filter((item) => item.kind === kind);
  if (intent.refundableOnly) {
    candidates = candidates.filter((item) => item.refundable);
  }

  const routeFiltered = candidates.filter((item) => {
    const originOk =
      kind !== "flight" ||
      !originQ ||
      `${item.originCode ?? ""} ${item.originCity ?? ""}`.toLowerCase().includes(originQ);
    const destOk =
      !destQ ||
      [item.destinationCode, item.destinationCity, item.title, ...item.searchAliases]
        .join(" ")
        .toLowerCase()
        .includes(destQ);
    return originOk && destOk;
  });

  if (routeFiltered.length > 0) {
    candidates = routeFiltered;
  }

  if (intent.maxPriceUsd && intent.maxPriceUsd > 0) {
    const withinBudget = candidates.filter((item) => item.priceUsd <= intent.maxPriceUsd!);
    if (withinBudget.length > 0) {
      candidates = withinBudget;
    }
  }

  candidates.sort((a, b) => a.priceUsd - b.priceUsd);
  const chosen = candidates[0] ?? HORIZON_CATALOG[0]!;

  return {
    id: chosen.id,
    kind: chosen.kind,
    provider: chosen.provider,
    title: chosen.title,
    subtitle: chosen.subtitle,
    refundable: chosen.refundable,
    cancellationPolicy: chosen.cancellationPolicy,
    priceUsd: chosen.priceUsd,
    currency: chosen.currency,
    details: chosen.details,
  };
}

function buildSearchUrl(portalBaseUrl: string, formData: BookingFormData): string {
  const params = new URLSearchParams();
  params.set("category", formData.searchQuery.category);
  if (formData.searchQuery.origin) params.set("origin", formData.searchQuery.origin);
  if (formData.searchQuery.destination) params.set("destination", formData.searchQuery.destination);
  if (formData.searchQuery.startDate) params.set("startDate", formData.searchQuery.startDate);
  if (formData.searchQuery.endDate) params.set("endDate", formData.searchQuery.endDate);
  params.set("travelers", String(formData.searchQuery.travelers));
  if (formData.searchQuery.refundableOnly) params.set("refundableOnly", "true");
  return `${portalBaseUrl}/book?${params.toString()}`;
}

function buildDirectReplayUrl(portalBaseUrl: string, formData: BookingFormData): string {
  const params = new URLSearchParams();
  params.set("optionId", formData.optionId);
  params.set("category", formData.searchQuery.category);
  if (formData.searchQuery.startDate) params.set("startDate", formData.searchQuery.startDate);
  if (formData.searchQuery.endDate) params.set("endDate", formData.searchQuery.endDate);
  params.set("travelers", String(formData.searchQuery.travelers));
  return `${portalBaseUrl}/book?${params.toString()}`;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

function isLocalhostUrl(url: string): boolean {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "::1";
  } catch {
    return true;
  }
}

function renderSimulatedCaptureSvg(opts: {
  url: string;
  heading: string;
  badge: string;
  badgeFill: string;
  lines: string[];
  cta: string;
}): string {
  const esc = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const lineTags = opts.lines
    .map(
      (line, idx) =>
        `<text x="36" y="${132 + idx * 24}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="13" fill="#334155">${esc(line)}</text>`,
    )
    .join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">
  <rect width="800" height="450" fill="#f8fafc"/>
  <rect x="0" y="0" width="800" height="40" fill="#ffffff"/>
  <line x1="0" y1="40" x2="800" y2="40" stroke="#e2e8f0"/>
  <rect x="24" y="10" width="600" height="20" rx="4" fill="#f1f5f9" stroke="#e2e8f0"/>
  <text x="34" y="24" font-family="ui-monospace, monospace" font-size="11" fill="#475569">${esc(opts.url)}</text>
  <rect x="24" y="60" width="752" height="366" rx="6" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="36" y="92" font-family="Inter, system-ui, sans-serif" font-size="18" font-weight="600" fill="#0f172a">${esc(opts.heading)}</text>
  <rect x="580" y="74" width="180" height="26" rx="4" fill="${opts.badgeFill}"/>
  <text x="670" y="91" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="600" fill="#0f172a">${esc(opts.badge)}</text>
  <line x1="36" y1="108" x2="764" y2="108" stroke="#e2e8f0"/>
  ${lineTags}
  <rect x="36" y="362" width="250" height="40" rx="6" fill="#0f172a"/>
  <text x="161" y="387" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="600" fill="#ffffff">${esc(opts.cta)}</text>
</svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

function expandAllowedDomains(domains: string[]): string[] {
  const expanded = new Set<string>();
  for (const raw of domains) {
    const host = raw.trim().toLowerCase();
    if (!host) continue;
    expanded.add(host);
    if (!host.startsWith("*.")) {
      expanded.add(`*.${host}`);
      if (host.startsWith("www.")) {
        const bare = host.slice(4);
        expanded.add(bare);
        expanded.add(`*.${bare}`);
      }
    }
  }
  return Array.from(expanded);
}

function hasTelnyxTransport(client?: TelnyxPlatformClient): client is TelnyxPlatformClient & {
  get: NonNullable<TelnyxPlatformClient["get"]>;
  delete: NonNullable<TelnyxPlatformClient["delete"]>;
} {
  return Boolean(
    client &&
      typeof client.post === "function" &&
      typeof client.get === "function" &&
      typeof client.delete === "function",
  );
}

/**
 * Typed client for the Telnyx Agent Browser API (`/browser_sessions`, `/actions`, `/artifacts`).
 *
 * Uses the Edge Compute `env.TELNYX` platform client when available (so requests hit the
 * matching Telnyx Edge cluster transport automatically without hardcoding an API host),
 * falling back to `fetch(${apiBaseUrl}/...)` with `TELNYX_API_KEY` outside Edge Compute.
 */
export class TelnyxBrowserClient {
  private readonly apiKey: string | undefined;
  private readonly apiBaseUrl: string;
  private readonly telnyxClient: TelnyxPlatformClient | undefined;
  private readonly observations = new Map<string, BrowserObservation>();
  private actionSeq = 0;

  constructor(options: {
    apiKey?: string;
    apiBaseUrl: string;
    telnyxClient?: TelnyxPlatformClient;
  }) {
    this.apiKey = options.apiKey;
    this.apiBaseUrl = options.apiBaseUrl;
    this.telnyxClient = options.telnyxClient;
  }

  private headers(): Record<string, string> {
    return {
      ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}),
      "Content-Type": "application/json",
    };
  }

  private async apiGet<T>(path: string): Promise<{ status: number; data: T | null }> {
    if (hasTelnyxTransport(this.telnyxClient)) {
      try {
        const payload = (await this.telnyxClient.get(path)) as T;
        return { status: 200, data: payload };
      } catch (err) {
        const status = (err as { status?: number })?.status;
        if (status === 404 || status === 410) return { status, data: null };
        throw err;
      }
    }

    const url = `${this.apiBaseUrl}${path}`;
    const res = await fetch(url, { method: "GET", headers: this.headers() });
    if (res.status === 404 || res.status === 410) return { status: res.status, data: null };
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      throw new Error(`GET ${url} failed (${res.status} ${res.statusText}): ${body.slice(0, 200)}`);
    }
    return { status: res.status, data: (await res.json()) as T };
  }

  private async apiPost<T>(path: string, body: Record<string, unknown>): Promise<T> {
    if (hasTelnyxTransport(this.telnyxClient)) {
      return (await this.telnyxClient.post(path, { body })) as T;
    }

    const url = `${this.apiBaseUrl}${path}`;
    const res = await fetch(url, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const errBody = await res.text().catch(() => "");
      throw new Error(
        `POST ${url} failed (${res.status} ${res.statusText}): ${errBody.slice(0, 200)}`,
      );
    }
    return (await res.json()) as T;
  }

  private async apiDelete(path: string): Promise<void> {
    if (hasTelnyxTransport(this.telnyxClient)) {
      try {
        await this.telnyxClient.delete(path);
      } catch (err) {
        const status = (err as { status?: number })?.status;
        if (status === 404 || status === 410) return;
        console.warn(`[errand-agent] DELETE ${path} failed:`, err);
      }
      return;
    }

    const url = `${this.apiBaseUrl}${path}`;
    const res = await fetch(url, { method: "DELETE", headers: this.headers() });
    if (res.status === 404 || res.status === 410) return;
    if (!res.ok) {
      console.warn(`[errand-agent] DELETE ${url} failed: ${res.status} ${res.statusText}`);
    }
  }

  getLastObservation(sessionId: string): BrowserObservation | undefined {
    return this.observations.get(sessionId);
  }

  async createSession(allowedDomains: string[]): Promise<BrowserSessionApiRecord> {
    const body: Record<string, unknown> = {
      policy: {
        allowed_domains: expandAllowedDomains(allowedDomains),
      },
      limits: {
        lifetime_s: BROWSER_LIFETIME_SECS,
        idle_timeout_s: Math.floor(BROWSER_IDLE_TIMEOUT_MS / 1000),
      },
      idempotency_key: `errand-agent:${crypto.randomUUID()}`,
    };

    const payload = await this.apiPost<{
      data?: BrowserSessionApiRecord;
      id?: string;
      status?: string;
    }>("/browser_sessions", body);

    const record = payload.data ?? {
      id: payload.id ?? "",
      status: payload.status ?? "provisioning",
    };
    if (!record.id) {
      throw new Error("Telnyx browser session response did not include an id");
    }
    return record;
  }

  async getSession(sessionId: string): Promise<BrowserSessionApiRecord | null> {
    const res = await this.apiGet<{
      data?: BrowserSessionApiRecord;
      id?: string;
      status?: string;
    }>(`/browser_sessions/${encodeURIComponent(sessionId)}`);

    if (!res.data) return null;
    return (
      res.data.data ?? {
        id: res.data.id ?? sessionId,
        status: res.data.status ?? "unknown",
      }
    );
  }

  async waitForReady(sessionId: string, timeoutMs = 45_000): Promise<BrowserSessionApiRecord> {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const session = await this.getSession(sessionId);
      if (!session) {
        throw new Error(`Browser session ${sessionId} disappeared while provisioning`);
      }
      const status = session.status.toLowerCase();
      if (status === "ready" || status === "active" || status === "running") {
        return session;
      }
      if (status === "failed" || status === "expired" || status === "closed" || status === "error") {
        throw new Error(
          `Browser session ${sessionId} entered terminal status: ${session.status}${session.failure_reason ? ` (${session.failure_reason})` : ""}`,
        );
      }
      await new Promise((resolve) => setTimeout(resolve, BROWSER_READY_POLL_MS));
    }
    throw new Error(`Timed out waiting for browser session ${sessionId} to become ready`);
  }

  async runAction(
    sessionId: string,
    action: Record<string, unknown>,
  ): Promise<BrowserActionResponse> {
    this.actionSeq += 1;
    let response = await this.apiPost<BrowserActionResponse>(
      `/browser_sessions/${encodeURIComponent(sessionId)}/actions`,
      {
        ...action,
        include_observation: true,
        idempotency_key: `${sessionId}:${this.actionSeq}:${Date.now()}`,
      },
    );

    // Per Telnyx OpenAPI spec: POST /actions may return HTTP 202 with status "queued"|"running".
    const actionId = response.data?.id;
    let pollAttempts = 0;
    while (
      actionId &&
      (response.data?.status === "queued" || response.data?.status === "running") &&
      pollAttempts < 30
    ) {
      pollAttempts += 1;
      await new Promise((resolve) => setTimeout(resolve, 1000));
      const polled = await this.apiGet<BrowserActionResponse>(
        `/browser_sessions/${encodeURIComponent(sessionId)}/actions/${encodeURIComponent(actionId)}`,
      );
      if (polled.data) {
        response = polled.data;
      }
    }

    const obs = response.data?.result?.observation;
    if (obs) {
      this.observations.set(sessionId, obs);
    }

    if (response.data?.status === "failed" || response.data?.status === "unknown") {
      const code = response.data.error?.code ?? response.data.status;
      const err = new Error(
        response.data.error?.message ? `${code}: ${response.data.error.message}` : code,
      ) as Error & { code?: string };
      err.code = code;
      throw err;
    }

    return response;
  }

  async runRefAction(
    sessionId: string,
    action: Record<string, unknown>,
  ): Promise<BrowserActionResponse> {
    if (!this.observations.get(sessionId)?.observation_id) {
      await this.runAction(sessionId, { type: "observe" });
    }
    const obsId = this.observations.get(sessionId)?.observation_id;
    try {
      return await this.runAction(sessionId, {
        ...action,
        ...(obsId ? { observation_id: obsId } : {}),
      });
    } catch (err) {
      if ((err as { code?: string })?.code === "stale_observation") {
        await this.runAction(sessionId, { type: "observe" });
        const freshId = this.observations.get(sessionId)?.observation_id;
        return this.runAction(sessionId, {
          ...action,
          ...(freshId ? { observation_id: freshId } : {}),
        });
      }
      throw err;
    }
  }

  findRef(
    sessionId: string,
    matcher: { roles?: string[]; nameIncludes: string },
  ): string | null {
    const obs = this.observations.get(sessionId);
    if (!obs?.refs) return null;
    const needle = matcher.nameIncludes.toLowerCase();
    const allowedRoles = matcher.roles?.map((r) => r.toLowerCase());

    for (const [ref, meta] of Object.entries(obs.refs)) {
      const role = (meta.role ?? "").toLowerCase();
      const name = (meta.name ?? "").toLowerCase();
      if (allowedRoles && !allowedRoles.includes(role)) continue;
      if (name.includes(needle)) return ref;
    }
    return null;
  }

  async closeSession(sessionId: string): Promise<void> {
    this.observations.delete(sessionId);
    await this.apiDelete(`/browser_sessions/${encodeURIComponent(sessionId)}`);
  }

  /**
   * Captures a browser screenshot via `{ type: "screenshot" }`, resolves the artifact
   * download URL (`/browser_sessions/{id}/artifacts/{artifactId}`), and converts image
   * bytes into a self-contained data URL for reliable dashboard rendering.
   */
  async captureScreenshot(
    sessionId: string,
    stage: TaskScreenshot["stage"],
    caption: string,
    pageUrl: string,
  ): Promise<TaskScreenshot> {
    const response = await this.runAction(sessionId, { type: "screenshot" });

    let dataUrl = "";
    const artifactId =
      response.data?.result?.artifact?.artifact_id ?? response.data?.result?.artifact_id;

    if (artifactId) {
      const artifact = await this.apiGet<{
        data?: { download_url?: string; content_type?: string };
      }>(
        `/browser_sessions/${encodeURIComponent(sessionId)}/artifacts/${encodeURIComponent(artifactId)}`,
      );
      const downloadUrl = artifact.data?.data?.download_url;
      if (downloadUrl) {
        dataUrl = await this.downloadImageAsDataUrl(downloadUrl);
      }
    }

    if (!dataUrl) {
      const inlineBase64 =
        response.data?.base64 ??
        response.data?.image_base64 ??
        response.data?.screenshot ??
        response.base64 ??
        response.screenshot;
      if (inlineBase64) {
        dataUrl = inlineBase64.startsWith("data:")
          ? inlineBase64
          : `data:image/png;base64,${inlineBase64}`;
      } else {
        const artifactUrl =
          response.data?.artifact_url ??
          response.data?.image_url ??
          response.data?.url ??
          response.url;
        if (artifactUrl) {
          dataUrl = await this.downloadImageAsDataUrl(artifactUrl);
        }
      }
    }

    return {
      id: `shot-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`,
      stage,
      caption,
      url: dataUrl,
      pageUrl,
      capturedAt: new Date().toISOString(),
    };
  }

  private async downloadImageAsDataUrl(url: string): Promise<string> {
    try {
      // Per Telnyx BrowserSessions spec: `download_url` is a signed relative path
      // starting with `/v2/artifact_downloads/...` that requires Bearer auth.
      const apiOrigin = this.apiBaseUrl.replace(/\/v2$/, "");
      const resolvedUrl = url.startsWith("/") ? `${apiOrigin}${url}` : url;
      const needsAuth =
        resolvedUrl.startsWith(apiOrigin) || resolvedUrl.startsWith("https://api.telnyx.com");

      const res = await fetch(resolvedUrl, {
        headers:
          needsAuth && this.apiKey
            ? { Authorization: `Bearer ${this.apiKey}` }
            : undefined,
      });
      if (!res.ok) return resolvedUrl;
      const contentType = res.headers.get("content-type") ?? "image/png";
      const buffer = new Uint8Array(await res.arrayBuffer());
      return `data:${contentType};base64,${bytesToBase64(buffer)}`;
    } catch {
      return url;
    }
  }
}

/**
 * High-level browser orchestrator implementing:
 * - Phase A (`prepareBooking`): Search -> Select -> Fill -> Review Gate + Screenshots
 * - Phase B (`finalizeBooking`): Active submit OR 5-minute timeout fresh-session replay
 * - Phase C (`cancelBooking`): Clean session teardown on `NO`
 */
export class BrowserController {
  private readonly config: ResolvedAgentConfig;
  private readonly client: TelnyxBrowserClient | null;
  private readonly useSimulation: boolean;

  constructor(config: ResolvedAgentConfig, telnyxClient?: TelnyxPlatformClient) {
    this.config = config;
    const canCallLive = hasTelnyxTransport(telnyxClient) || Boolean(config.telnyxApiKey);
    this.client = canCallLive
      ? new TelnyxBrowserClient({
          apiKey: config.telnyxApiKey,
          apiBaseUrl: config.telnyxApiBaseUrl,
          telnyxClient,
        })
      : null;

    if (config.browserSimulationMode === "force_sim") {
      this.useSimulation = true;
    } else if (config.browserSimulationMode === "force_live") {
      this.useSimulation = !this.client;
    } else {
      // Auto: use real Telnyx Agent Browser whenever Telnyx transport/key is set and portal is public.
      this.useSimulation = !this.client || isLocalhostUrl(config.portalBaseUrl);
    }
  }

  isSimulationMode(): boolean {
    return this.useSimulation;
  }

  /**
   * Phase A: Opens Horizon Stays & Flights, selects the cheapest matching option,
   * fills traveler details, advances to Step 3 Final Review, captures screenshots,
   * and pauses BEFORE clicking `"Confirm & Submit Booking"`.
   */
  async prepareBooking(params: {
    intent: ParsedErrandIntent;
    fromPhone: string;
    travelerHint?: TravelerHint;
  }): Promise<PrepareBookingResult> {
    const startedMs = Date.now();
    const startedAt = new Date(startedMs).toISOString();
    const selectedOption = selectCheapestMatchingOption(params.intent);

    const startDate =
      params.intent.departDate ??
      params.intent.checkInDate ??
      new Date(Date.now() + 7 * 86_400_000).toISOString().slice(0, 10);
    const endDate = params.intent.returnDate ?? params.intent.checkOutDate;

    const formData: BookingFormData = {
      portalUrl: `${this.config.portalBaseUrl}/book`,
      optionId: selectedOption.id,
      searchQuery: {
        category: selectedOption.kind,
        origin: params.intent.origin,
        destination: params.intent.destination,
        startDate,
        endDate,
        travelers: params.intent.travelers,
        refundableOnly: params.intent.refundableOnly,
      },
      traveler: {
        firstName: params.travelerHint?.firstName || this.config.defaultTraveler.firstName,
        lastName: params.travelerHint?.lastName || this.config.defaultTraveler.lastName,
        email: params.travelerHint?.email || this.config.defaultTraveler.email,
        phone: this.config.defaultTraveler.phone || params.fromPhone,
        specialRequests: params.intent.notes,
      },
      paymentMethodLabel: this.config.defaultTraveler.paymentMethodLabel,
    };

    const searchUrl = buildSearchUrl(this.config.portalBaseUrl, formData);

    if (this.useSimulation || !this.client) {
      return this.prepareBookingSimulated(selectedOption, formData, searchUrl, startedMs);
    }

    const events: TaskEvent[] = [];
    const screenshots: TaskScreenshot[] = [];

    const session = await this.client.createSession(this.config.allowedBrowserDomains);
    await this.client.waitForReady(session.id);
    events.push(
      makeEvent(
        "browser_started",
        `Provisioned Telnyx Agent Browser session ${session.id} (allowed domains: ${this.config.allowedBrowserDomains.join(", ")}).`,
      ),
    );

    // 1. Navigate to filtered search results & observe accessibility tree
    await this.client.runAction(session.id, {
      type: "navigate",
      url: searchUrl,
      wait_until: "load",
    });
    screenshots.push(
      await this.client.captureScreenshot(
        session.id,
        "search_results",
        `Search results on Horizon Stays & Flights (${selectedOption.kind}, refundableOnly=${Boolean(formData.searchQuery.refundableOnly)})`,
        searchUrl,
      ),
    );

    // 2. Select cheapest matching option via ref (or direct optionId URL if multiple cards share the label)
    const selectRef = this.client.findRef(session.id, {
      roles: ["button"],
      nameIncludes: "select option",
    });
    const obsTree = this.client.getLastObservation(session.id)?.tree ?? "";
    const selectMatches = Object.values(this.client.getLastObservation(session.id)?.refs ?? {}).filter(
      (r) =>
        (r.role ?? "").toLowerCase() === "button" &&
        (r.name ?? "").toLowerCase().includes("select option"),
    );

    if (selectRef && selectMatches.length === 1 && obsTree.includes(selectedOption.title)) {
      await this.client.runRefAction(session.id, {
        type: "click",
        ref: selectRef,
        wait: "dom_stable",
      });
    } else {
      const directUrl = buildDirectReplayUrl(this.config.portalBaseUrl, formData);
      await this.client.runAction(session.id, {
        type: "navigate",
        url: directUrl,
        wait_until: "load",
      });
    }

    events.push(
      makeEvent(
        "option_selected",
        `Selected ${selectedOption.title} ($${selectedOption.priceUsd}, ${selectedOption.refundable ? "100% Refundable" : "Non-refundable"}).`,
      ),
    );

    // 3. Fill Step 2 traveler form fields by accessibility ref
    await this.fillTravelerFormLive(this.client, session.id, formData);
    events.push(
      makeEvent(
        "form_filled",
        `Filled traveler details for ${formData.traveler.firstName} ${formData.traveler.lastName} and persisted replay payload.`,
      ),
    );
    screenshots.push(
      await this.client.captureScreenshot(
        session.id,
        "checkout_prefilled",
        `Step 2 traveler form filled for ${formData.traveler.firstName} ${formData.traveler.lastName}`,
        `${this.config.portalBaseUrl}/book`,
      ),
    );

    // 4. Advance to Step 3 Final Review and PAUSE before clicking Confirm & Submit Booking
    const continueRef = this.client.findRef(session.id, {
      roles: ["button"],
      nameIncludes: "continue to review",
    });
    if (!continueRef) {
      throw new Error('Could not locate "Continue to Review" button ref on Step 2 checkout form');
    }
    await this.client.runRefAction(session.id, {
      type: "click",
      ref: continueRef,
      wait: "dom_stable",
    });
    screenshots.push(
      await this.client.captureScreenshot(
        session.id,
        "confirmation_review",
        "Paused at Step 3 Final Review — awaiting user SMS YES/NO approval",
        `${this.config.portalBaseUrl}/book`,
      ),
    );
    events.push(
      makeEvent(
        "screenshot_captured",
        "Captured final review screenshot and paused before submission.",
      ),
    );

    const nowMs = Date.now();
    const browserSession: BrowserSessionState = {
      sessionId: session.id,
      status: "active",
      startedAt,
      lastActivityAt: new Date(nowMs).toISOString(),
      idleExpiresAt: new Date(nowMs + BROWSER_IDLE_TIMEOUT_MS).toISOString(),
      replayCount: 0,
      activeDurationMs: Math.max(1000, nowMs - startedMs),
    };

    return {
      selectedOption,
      formData,
      browserSession,
      screenshots,
      events,
      simulated: false,
    };
  }

  /**
   * Phase B: Called when the user replies `YES`.
   * Checks whether the existing browser session is still alive within its 5-minute idle window.
   * If expired, spawns a fresh session and replays the saved `formData` before submitting.
   */
  async finalizeBooking(
    task: ErrandTask,
    options?: { forceSessionExpired?: boolean },
  ): Promise<FinalizeBookingResult> {
    if (!task.selectedOption || !task.formData || !task.browserSession) {
      throw new Error("Task is missing selectedOption, formData, or browserSession for submission");
    }

    const phaseStartMs = Date.now();
    const prevSession = task.browserSession;
    const isPastIdleWindow = Date.now() >= Date.parse(prevSession.idleExpiresAt);

    if (this.useSimulation || !this.client) {
      const needsReplay = Boolean(options?.forceSessionExpired) || isPastIdleWindow;
      return this.finalizeBookingSimulated(task, needsReplay, phaseStartMs);
    }

    const events: TaskEvent[] = [];
    const screenshots: TaskScreenshot[] = [];

    // Check live session health if within idle window and not forced expired
    let activeSessionId: string | null = null;
    if (!options?.forceSessionExpired && !isPastIdleWindow) {
      try {
        const live = await this.client.getSession(prevSession.sessionId);
        const st = live?.status.toLowerCase();
        if (live && (st === "ready" || st === "active" || st === "running")) {
          activeSessionId = prevSession.sessionId;
        }
      } catch {
        activeSessionId = null;
      }
    }

    let replayed = false;
    let sessionId = activeSessionId;

    if (!sessionId) {
      replayed = true;
      const fresh = await this.client.createSession(this.config.allowedBrowserDomains);
      await this.client.waitForReady(fresh.id);
      sessionId = fresh.id;

      events.push(
        makeEvent(
          "session_replayed",
          `Original session ${prevSession.sessionId} expired (5m idle timeout). Spawned fresh session ${sessionId} and replaying saved checkout payload.`,
        ),
      );

      const replayUrl = buildDirectReplayUrl(this.config.portalBaseUrl, task.formData);
      await this.client.runAction(sessionId, {
        type: "navigate",
        url: replayUrl,
        wait_until: "load",
      });
      await this.fillTravelerFormLive(this.client, sessionId, task.formData);
      const continueRef = this.client.findRef(sessionId, {
        roles: ["button"],
        nameIncludes: "continue to review",
      });
      if (!continueRef) {
        throw new Error('Could not locate "Continue to Review" button ref during session replay');
      }
      await this.client.runRefAction(sessionId, {
        type: "click",
        ref: continueRef,
        wait: "dom_stable",
      });
    } else {
      await this.client.runAction(sessionId, { type: "observe" });
    }

    // Click Confirm & Submit Booking on Step 3
    const confirmRef = this.client.findRef(sessionId, {
      roles: ["button"],
      nameIncludes: "confirm & submit booking",
    });
    if (!confirmRef) {
      throw new Error('Could not locate "Confirm & Submit Booking" button ref on Step 3 review');
    }
    const observed = await this.client.runRefAction(sessionId, {
      type: "click",
      ref: confirmRef,
      wait: "dom_stable",
    });
    const confirmedShot = await this.client.captureScreenshot(
      sessionId,
      "booking_confirmed",
      replayed
        ? "Replayed checkout in fresh session and confirmed booking"
        : "Clicked Confirm & Submit Booking in active session",
      `${this.config.portalBaseUrl}/book`,
    );
    screenshots.push(confirmedShot);

    const extractedCode =
      extractConfirmationCodeFromObserve(observed) ??
      generateDeterministicCode(
        task.formData.optionId,
        task.formData.traveler.email,
        task.formData.searchQuery.startDate,
      );

    await this.client.closeSession(sessionId);

    const endMs = Date.now();
    const totalActiveMs = prevSession.activeDurationMs + Math.max(1000, endMs - phaseStartMs);
    const totalChargedUsd =
      task.selectedOption.kind === "flight"
        ? task.selectedOption.priceUsd * task.formData.searchQuery.travelers
        : task.selectedOption.priceUsd;

    const confirmation: BookingConfirmation = {
      confirmationCode: extractedCode,
      confirmedAt: new Date(endMs).toISOString(),
      totalChargedUsd,
      summary: `${task.selectedOption.title} (${task.formData.searchQuery.startDate})`,
    };

    events.push(
      makeEvent(
        "booking_submitted",
        `Clicked Confirm & Submit Booking. Reservation confirmed with code ${confirmation.confirmationCode}.`,
      ),
    );

    const updatedSession: BrowserSessionState = {
      sessionId,
      status: replayed ? "replayed" : "closed",
      startedAt: replayed ? new Date(phaseStartMs).toISOString() : prevSession.startedAt,
      lastActivityAt: new Date(endMs).toISOString(),
      idleExpiresAt: prevSession.idleExpiresAt,
      endedAt: new Date(endMs).toISOString(),
      replayedFromSessionId: replayed ? prevSession.sessionId : prevSession.replayedFromSessionId,
      replayCount: prevSession.replayCount + (replayed ? 1 : 0),
      activeDurationMs: totalActiveMs,
    };

    return {
      browserSession: updatedSession,
      confirmation,
      screenshots,
      events,
      replayed,
      simulated: false,
    };
  }

  /**
   * Phase C: Called when the user replies `NO`. Closes any active browser session cleanly.
   */
  async cancelBooking(task: ErrandTask): Promise<CancelBookingResult> {
    const events: TaskEvent[] = [];
    const prevSession = task.browserSession;
    if (!prevSession) {
      return { events };
    }

    if (!this.useSimulation && this.client && prevSession.status === "active") {
      await this.client.closeSession(prevSession.sessionId);
    }

    const nowIso = new Date().toISOString();
    events.push(
      makeEvent(
        "task_cancelled",
        `Closed browser session ${prevSession.sessionId} without submitting checkout.`,
      ),
    );

    return {
      browserSession: {
        ...prevSession,
        status: "closed",
        endedAt: nowIso,
      },
      events,
    };
  }

  private async fillTravelerFormLive(
    client: TelnyxBrowserClient,
    sessionId: string,
    formData: BookingFormData,
  ): Promise<void> {
    if (!client.getLastObservation(sessionId)?.refs) {
      await client.runAction(sessionId, { type: "observe" });
    }

    const fillByLabel = async (labelIncludes: string, value: string, required = true) => {
      const ref = client.findRef(sessionId, {
        roles: ["textbox", "searchbox"],
        nameIncludes: labelIncludes,
      });
      if (!ref) {
        if (required) {
          throw new Error(`Could not locate form input matching "${labelIncludes}"`);
        }
        return;
      }
      await client.runRefAction(sessionId, {
        type: "fill",
        ref,
        value,
      });
    };

    await fillByLabel("first name", formData.traveler.firstName, true);
    await fillByLabel("last name", formData.traveler.lastName, true);
    await fillByLabel("email", formData.traveler.email, true);
    await fillByLabel("phone", formData.traveler.phone, true);

    const paymentRef = client.findRef(sessionId, {
      roles: ["combobox", "listbox"],
      nameIncludes: "payment method",
    });
    if (paymentRef) {
      await client.runRefAction(sessionId, {
        type: "select",
        ref: paymentRef,
        value: formData.paymentMethodLabel,
      });
    }

    if (formData.traveler.specialRequests) {
      await fillByLabel(
        "special requests",
        formData.traveler.specialRequests.slice(0, 200),
        false,
      );
    }
  }

  private prepareBookingSimulated(
    selectedOption: BookingOption,
    formData: BookingFormData,
    searchUrl: string,
    startedMs: number,
  ): PrepareBookingResult {
    const sessionId = `bsess_sim_${crypto.randomUUID().slice(0, 10)}`;
    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();

    const screenshots: TaskScreenshot[] = [
      {
        id: `shot-${nowMs}-1`,
        stage: "search_results",
        caption: `Filtered ${selectedOption.kind === "flight" ? "Flights" : "Hotels"} on Horizon Stays & Flights`,
        url: renderSimulatedCaptureSvg({
          url: searchUrl,
          heading: "Horizon Stays & Flights — Search Results",
          badge: selectedOption.refundable ? "100% Refundable" : "Non-refundable",
          badgeFill: selectedOption.refundable ? "#d1fae5" : "#fee2e2",
          lines: [
            `Query: ${formData.searchQuery.category.toUpperCase()} | ${formData.searchQuery.origin ? `${formData.searchQuery.origin} -> ` : ""}${formData.searchQuery.destination}`,
            `Dates: ${formData.searchQuery.startDate}${formData.searchQuery.endDate ? ` to ${formData.searchQuery.endDate}` : ""} · Refundable Only: ${formData.searchQuery.refundableOnly ? "ON" : "OFF"}`,
            `Selected: ${selectedOption.title}`,
            `Price: $${selectedOption.priceUsd} USD · ${selectedOption.cancellationPolicy}`,
          ],
          cta: "Select Option",
        }),
        pageUrl: searchUrl,
        capturedAt: nowIso,
        width: 800,
        height: 450,
      },
      {
        id: `shot-${nowMs}-2`,
        stage: "checkout_prefilled",
        caption: `Step 2 Traveler Details filled for ${formData.traveler.firstName} ${formData.traveler.lastName}`,
        url: renderSimulatedCaptureSvg({
          url: `${this.config.portalBaseUrl}/book#step-2-details`,
          heading: "Step 2 of 3 — Traveler Details",
          badge: "Form Filled",
          badgeFill: "#dbeafe",
          lines: [
            `First Name: ${formData.traveler.firstName}    Last Name: ${formData.traveler.lastName}`,
            `Email: ${formData.traveler.email}`,
            `Phone: ${formData.traveler.phone}`,
            `Payment: ${formData.paymentMethodLabel}`,
          ],
          cta: "Continue to Review",
        }),
        pageUrl: `${this.config.portalBaseUrl}/book`,
        capturedAt: nowIso,
        width: 800,
        height: 450,
      },
      {
        id: `shot-${nowMs}-3`,
        stage: "confirmation_review",
        caption: "Paused at Step 3 Final Review — awaiting user SMS YES/NO approval",
        url: renderSimulatedCaptureSvg({
          url: `${this.config.portalBaseUrl}/book#step-3-review`,
          heading: "Step 3 of 3 — Final Review & Confirmation",
          badge: "PAUSED FOR SMS YES",
          badgeFill: "#fef3c7",
          lines: [
            `Booking: ${selectedOption.title}`,
            `Policy: ${selectedOption.refundable ? "100% Refundable" : "Non-refundable"}`,
            `Traveler: ${formData.traveler.firstName} ${formData.traveler.lastName} <${formData.traveler.email}>`,
            `Total Due: $${selectedOption.priceUsd}.00 USD · ${formData.paymentMethodLabel}`,
          ],
          cta: "Confirm & Submit Booking",
        }),
        pageUrl: `${this.config.portalBaseUrl}/book`,
        capturedAt: nowIso,
        width: 800,
        height: 450,
      },
    ];

    const events: TaskEvent[] = [
      makeEvent(
        "browser_started",
        `Started browser session ${sessionId} (local simulation mode; allowed domains: ${this.config.allowedBrowserDomains.join(", ")}).`,
      ),
      makeEvent(
        "option_selected",
        `Selected ${selectedOption.title} ($${selectedOption.priceUsd}, ${selectedOption.refundable ? "100% Refundable" : "Non-refundable"}).`,
      ),
      makeEvent(
        "form_filled",
        `Filled checkout form for ${formData.traveler.firstName} ${formData.traveler.lastName} and saved replay payload.`,
      ),
      makeEvent(
        "screenshot_captured",
        "Captured search_results, form_filled, and confirmation_page screenshots; paused before submission.",
      ),
    ];

    const simulatedActiveMs = Math.max(4200, nowMs - startedMs);
    const browserSession: BrowserSessionState = {
      sessionId,
      status: "active",
      startedAt: new Date(startedMs).toISOString(),
      lastActivityAt: nowIso,
      idleExpiresAt: new Date(nowMs + BROWSER_IDLE_TIMEOUT_MS).toISOString(),
      replayCount: 0,
      activeDurationMs: simulatedActiveMs,
    };

    return {
      selectedOption,
      formData,
      browserSession,
      screenshots,
      events,
      simulated: true,
    };
  }

  private finalizeBookingSimulated(
    task: ErrandTask,
    needsReplay: boolean,
    phaseStartMs: number,
  ): FinalizeBookingResult {
    const prevSession = task.browserSession!;
    const formData = task.formData!;
    const selectedOption = task.selectedOption!;
    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();

    const sessionId = needsReplay
      ? `bsess_sim_replay_${crypto.randomUUID().slice(0, 8)}`
      : prevSession.sessionId;

    const confirmationCode = generateDeterministicCode(
      formData.optionId,
      formData.traveler.email,
      formData.searchQuery.startDate,
    );
    const totalChargedUsd =
      selectedOption.kind === "flight"
        ? selectedOption.priceUsd * formData.searchQuery.travelers
        : selectedOption.priceUsd;

    const events: TaskEvent[] = [];
    if (needsReplay) {
      events.push(
        makeEvent(
          "session_replayed",
          `Original session ${prevSession.sessionId} hit 5-minute idle timeout. Spawned fresh session ${sessionId} and replayed saved formData payload.`,
        ),
      );
    }

    events.push(
      makeEvent(
        "booking_submitted",
        `Clicked Confirm & Submit Booking on Horizon Stays & Flights. Confirmation code: ${confirmationCode}.`,
      ),
    );

    const screenshots: TaskScreenshot[] = [
      {
        id: `shot-${nowMs}-confirmed`,
        stage: "booking_confirmed",
        caption: needsReplay
          ? `Replayed in fresh session ${sessionId} and confirmed (${confirmationCode})`
          : `Submitted in active session ${sessionId} and confirmed (${confirmationCode})`,
        url: renderSimulatedCaptureSvg({
          url: `${this.config.portalBaseUrl}/book#confirmed`,
          heading: "Booking Confirmed — Horizon Stays & Flights",
          badge: `CONFIRMED · ${confirmationCode}`,
          badgeFill: "#d1fae5",
          lines: [
            `Confirmation Code: ${confirmationCode}`,
            `Booking: ${selectedOption.title}`,
            `Traveler: ${formData.traveler.firstName} ${formData.traveler.lastName} · ${formData.paymentMethodLabel}`,
            `Total Charged: $${totalChargedUsd.toFixed(2)} USD · ${nowIso}`,
          ],
          cta: "Reservation Complete",
        }),
        pageUrl: `${this.config.portalBaseUrl}/book`,
        capturedAt: nowIso,
        width: 800,
        height: 450,
      },
    ];

    const browserSession: BrowserSessionState = {
      sessionId,
      status: needsReplay ? "replayed" : "closed",
      startedAt: needsReplay ? new Date(phaseStartMs).toISOString() : prevSession.startedAt,
      lastActivityAt: nowIso,
      idleExpiresAt: prevSession.idleExpiresAt,
      endedAt: nowIso,
      replayedFromSessionId: needsReplay ? prevSession.sessionId : prevSession.replayedFromSessionId,
      replayCount: prevSession.replayCount + (needsReplay ? 1 : 0),
      activeDurationMs: prevSession.activeDurationMs + (needsReplay ? 5400 : 2100),
    };

    const confirmation: BookingConfirmation = {
      confirmationCode,
      confirmedAt: nowIso,
      totalChargedUsd,
      summary: `${selectedOption.title} (${formData.searchQuery.startDate})`,
    };

    return {
      browserSession,
      confirmation,
      screenshots,
      events,
      replayed: needsReplay,
      simulated: true,
    };
  }
}

function extractConfirmationCodeFromObserve(response: BrowserActionResponse): string | null {
  const blob = JSON.stringify(response);
  const match = blob.match(/\bHRZ-\d{6}\b/);
  return match?.[0] ?? null;
}

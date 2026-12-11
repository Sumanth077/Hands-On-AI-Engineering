import type {
  BookingConfirmation,
  BookingOption,
  ErrandCategory,
  ParsedErrandIntent,
} from "@shared/task";
import type { ResolvedAgentConfig, TelnyxPlatformClient } from "../env.ts";
import { estimateSmsSegments } from "../pricing/cost.ts";

export type ApprovalDecision = "APPROVED" | "REJECTED";

export interface TravelerHint {
  firstName?: string;
  lastName?: string;
  email?: string;
}

export interface IntentParseResult {
  intent: ParsedErrandIntent;
  travelerHint: TravelerHint;
  usage: {
    promptTokens: number;
    completionTokens: number;
    model: string;
  };
  source: "telnyx_inference" | "deterministic_fallback";
}

export interface SendSmsParams {
  to: string;
  text: string;
  from?: string;
  messagingProfileId?: string;
  apiKey?: string;
  apiBaseUrl: string;
  telnyxClient?: TelnyxPlatformClient;
  simulationMode?: boolean;
}

export interface SendSmsResult {
  messageId: string;
  simulated: boolean;
  segments: number;
  text: string;
}

const APPROVE_WORDS = new Set(["YES", "Y", "CONFIRM", "CONFIRMED", "APPROVE", "APPROVED"]);
const REJECT_WORDS = new Set(["NO", "N", "CANCEL", "STOP", "ABORT", "DENY"]);

/**
 * Classifies an inbound SMS as an explicit approval or rejection when the
 * conversation currently has a task in `AWAITING_APPROVAL` status.
 */
export function parseApprovalReply(text: string): ApprovalDecision | null {
  const normalized = text
    .trim()
    .toUpperCase()
    .replace(/[!.,?]+$/g, "")
    .trim();
  if (!normalized) return null;

  const firstToken = normalized.split(/\s+/)[0] ?? "";
  if (APPROVE_WORDS.has(normalized) || APPROVE_WORDS.has(firstToken)) {
    return "APPROVED";
  }
  if (REJECT_WORDS.has(normalized) || REJECT_WORDS.has(firstToken)) {
    return "REJECTED";
  }
  return null;
}

/** Formats the outbound human-in-the-loop approval prompt SMS. */
export function formatApprovalPromptSms(option: BookingOption): string {
  const refundability = option.refundable ? "100% Refundable" : "Non-refundable";
  return `Found ${option.title} ($${option.priceUsd}, ${refundability}). Form filled on Horizon Stays & Flights. Reply YES to submit or NO to stop.`;
}

/** Formats the outbound confirmation receipt SMS after clicking submit. */
export function formatCompletionSms(
  option: BookingOption,
  confirmation: BookingConfirmation,
): string {
  return `Booked! ${option.title} confirmed. Code: ${confirmation.confirmationCode}. Total: $${confirmation.totalChargedUsd}.`;
}

/** Formats the outbound cancellation receipt SMS when user replies NO. */
export function formatCancellationSms(option?: BookingOption): string {
  const title = option?.title ?? "your requested trip";
  return `Stopped. Booking for ${title} was cancelled—no charges made.`;
}

/** Formats an error notification SMS if automation cannot proceed. */
export function formatFailureSms(reason: string): string {
  return `Could not complete your booking request: ${reason}`;
}

/**
 * Parses an inbound SMS into a structured `ParsedErrandIntent` using Telnyx Inference
 * (`POST /v2/ai/openai/chat/completions`), preferring the Edge Compute `env.TELNYX`
 * binding when present and falling back cleanly to deterministic extraction when offline.
 */
export async function parseErrandIntent(
  text: string,
  config: ResolvedAgentConfig,
  telnyxClient?: TelnyxPlatformClient,
): Promise<IntentParseResult> {
  if (telnyxClient || config.telnyxApiKey) {
    try {
      const llmResult = await parseIntentWithTelnyxInference(text, config, telnyxClient);
      if (llmResult) return llmResult;
    } catch (err) {
      console.warn(
        "[errand-agent] Telnyx Inference intent parse failed, falling back to deterministic parser:",
        err instanceof Error ? err.message : String(err),
      );
    }
  }

  return parseIntentDeterministically(text, config.inferenceModel);
}

interface InferencePayload {
  category?: string;
  origin?: string | null;
  destination?: string | null;
  departDate?: string | null;
  returnDate?: string | null;
  checkInDate?: string | null;
  checkOutDate?: string | null;
  travelers?: number | null;
  maxPriceUsd?: number | null;
  refundableOnly?: boolean | null;
  notes?: string | null;
  travelerFirstName?: string | null;
  travelerLastName?: string | null;
  travelerEmail?: string | null;
}

async function parseIntentWithTelnyxInference(
  text: string,
  config: ResolvedAgentConfig,
  telnyxClient?: TelnyxPlatformClient,
): Promise<IntentParseResult | null> {
  const todayIso = new Date().toISOString().slice(0, 10);
  const systemPrompt = [
    "You extract structured travel booking requests from short SMS messages.",
    `Today's date is ${todayIso}.`,
    "Return ONLY valid JSON with these keys:",
    `{"category":"flight"|"hotel","origin":string|null,"destination":string,"departDate":"YYYY-MM-DD"|null,"returnDate":"YYYY-MM-DD"|null,"checkInDate":"YYYY-MM-DD"|null,"checkOutDate":"YYYY-MM-DD"|null,"travelers":number,"maxPriceUsd":number|null,"refundableOnly":boolean,"notes":string|null,"travelerFirstName":string|null,"travelerLastName":string|null,"travelerEmail":string|null}`,
    "Use 3-letter IATA codes for flights when recognizable (SFO, JFK, AUS, ORD, MIA, LAX, SEA, BOS) and city names for hotels.",
  ].join(" ");

  const requestBody: Record<string, unknown> = {
    model: config.inferenceModel,
    temperature: 0,
    max_tokens: 350,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: text },
    ],
  };

  let body: {
    model?: string;
    choices?: Array<{ message?: { content?: string } }>;
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };

  if (telnyxClient && typeof telnyxClient.post === "function") {
    body = (await telnyxClient.post("/ai/openai/chat/completions", {
      body: requestBody,
    })) as typeof body;
  } else {
    const res = await fetch(`${config.telnyxApiBaseUrl}/ai/openai/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${config.telnyxApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(requestBody),
    });

    if (!res.ok) {
      throw new Error(`Telnyx Inference HTTP ${res.status} ${res.statusText}`);
    }

    body = (await res.json()) as typeof body;
  }

  const rawContent = body.choices?.[0]?.message?.content?.trim();
  if (!rawContent) return null;

  const jsonMatch = rawContent.match(/\{[\s\S]*\}/);
  if (!jsonMatch) return null;

  const parsed = JSON.parse(jsonMatch[0]) as InferencePayload;
  const fallback = parseIntentDeterministically(text, config.inferenceModel);

  const category: ErrandCategory =
    parsed.category === "hotel"
      ? "hotel"
      : parsed.category === "flight"
        ? "flight"
        : fallback.intent.category;

  const intent: ParsedErrandIntent = {
    category,
    origin: parsed.origin ?? fallback.intent.origin,
    destination: parsed.destination || fallback.intent.destination,
    departDate:
      category === "flight" ? (parsed.departDate ?? fallback.intent.departDate) : undefined,
    returnDate:
      category === "flight" ? (parsed.returnDate ?? fallback.intent.returnDate) : undefined,
    checkInDate:
      category === "hotel" ? (parsed.checkInDate ?? fallback.intent.checkInDate) : undefined,
    checkOutDate:
      category === "hotel" ? (parsed.checkOutDate ?? fallback.intent.checkOutDate) : undefined,
    travelers:
      typeof parsed.travelers === "number" && parsed.travelers >= 1
        ? Math.min(6, Math.round(parsed.travelers))
        : fallback.intent.travelers,
    maxPriceUsd:
      typeof parsed.maxPriceUsd === "number" && parsed.maxPriceUsd > 0
        ? parsed.maxPriceUsd
        : fallback.intent.maxPriceUsd,
    refundableOnly:
      typeof parsed.refundableOnly === "boolean"
        ? parsed.refundableOnly
        : fallback.intent.refundableOnly,
    notes: parsed.notes ?? fallback.intent.notes,
  };

  const travelerHint: TravelerHint = {
    firstName: parsed.travelerFirstName ?? fallback.travelerHint.firstName,
    lastName: parsed.travelerLastName ?? fallback.travelerHint.lastName,
    email: parsed.travelerEmail ?? fallback.travelerHint.email,
  };

  return {
    intent,
    travelerHint,
    usage: {
      promptTokens: body.usage?.prompt_tokens ?? estimateTokenCount(systemPrompt + text),
      completionTokens: body.usage?.completion_tokens ?? estimateTokenCount(rawContent),
      model: body.model ?? config.inferenceModel,
    },
    source: "telnyx_inference",
  };
}

const CITY_OR_AIRPORT_PATTERNS: Array<{ pattern: RegExp; code: string; city: string }> = [
  { pattern: /\b(sfo|san francisco)\b/i, code: "SFO", city: "San Francisco" },
  { pattern: /\b(jfk|nyc|new york|manhattan)\b/i, code: "JFK", city: "New York" },
  { pattern: /\b(aus|austin)\b/i, code: "AUS", city: "Austin" },
  { pattern: /\b(ord|chicago)\b/i, code: "ORD", city: "Chicago" },
  { pattern: /\b(mia|miami)\b/i, code: "MIA", city: "Miami" },
  { pattern: /\b(lax|los angeles)\b/i, code: "LAX", city: "Los Angeles" },
  { pattern: /\b(sea|seattle)\b/i, code: "SEA", city: "Seattle" },
  { pattern: /\b(bos|boston)\b/i, code: "BOS", city: "Boston" },
];

const MONTHS: Record<string, string> = {
  jan: "01",
  january: "01",
  feb: "02",
  february: "02",
  mar: "03",
  march: "03",
  apr: "04",
  april: "04",
  may: "05",
  jun: "06",
  june: "06",
  jul: "07",
  july: "07",
  aug: "08",
  august: "08",
  sep: "09",
  sept: "09",
  september: "09",
  oct: "10",
  october: "10",
  nov: "11",
  november: "11",
  dec: "12",
  december: "12",
};

function defaultDateOffset(days: number): string {
  const date = new Date();
  date.setUTCDate(date.getUTCDate() + days);
  return date.toISOString().slice(0, 10);
}

function extractDates(text: string): string[] {
  const found: string[] = [];

  for (const isoMatch of text.matchAll(/\b(20\d{2}-\d{2}-\d{2})\b/g)) {
    if (isoMatch[1]) found.push(isoMatch[1]);
  }
  if (found.length > 0) return found;

  const year = new Date().getUTCFullYear();
  const monthRegex =
    /\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?\b/gi;
  for (const match of text.matchAll(monthRegex)) {
    const monthKey = match[1]?.toLowerCase() ?? "";
    const dayNum = Number.parseInt(match[2] ?? "", 10);
    const monthNum = MONTHS[monthKey];
    if (monthNum && dayNum >= 1 && dayNum <= 31) {
      found.push(`${year}-${monthNum}-${String(dayNum).padStart(2, "0")}`);
    }
  }
  return found;
}

function extractTravelerHint(text: string): TravelerHint {
  const emailMatch = text.match(/\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/);
  const nameMatch = text.match(/\bfor\s+([A-Z][a-z]+)\s+([A-Z][a-z]+)\b/);
  return {
    firstName: nameMatch?.[1],
    lastName: nameMatch?.[2],
    email: emailMatch?.[1],
  };
}

export function parseIntentDeterministically(
  text: string,
  model = "deterministic-parser",
): IntentParseResult {
  const isHotel = /\b(hotel|stay|room|suite|check[\s-]?in|night|nights)\b/i.test(text);
  const category: ErrandCategory = isHotel ? "hotel" : "flight";

  const mentions: Array<{ index: number; code: string; city: string }> = [];
  for (const entry of CITY_OR_AIRPORT_PATTERNS) {
    const m = entry.pattern.exec(text);
    if (m && m.index !== undefined) {
      mentions.push({ index: m.index, code: entry.code, city: entry.city });
    }
  }
  mentions.sort((a, b) => a.index - b.index);

  let origin: string | undefined;
  let destination = category === "hotel" ? "New York" : "JFK";

  if (category === "flight") {
    if (mentions.length >= 2) {
      origin = mentions[0]?.code;
      destination = mentions[1]?.code ?? destination;
    } else if (mentions.length === 1) {
      const fromOnly = new RegExp(`\\bfrom\\s+${mentions[0]?.code}\\b`, "i").test(text);
      if (fromOnly) {
        origin = mentions[0]?.code;
      } else {
        destination = mentions[0]?.code ?? destination;
      }
    }
  } else if (mentions.length >= 1) {
    destination = mentions[mentions.length - 1]?.city ?? destination;
  }

  const dates = extractDates(text);
  const startDate = dates[0] ?? defaultDateOffset(7);
  const endDate = dates[1] ?? (category === "hotel" ? defaultDateOffset(9) : undefined);

  const nonRefundableExplicit = /\bnon[\s-]?refundable\b/i.test(text);
  const refundableOnly =
    !nonRefundableExplicit && /\b(refundable|flexible|free cancel)/i.test(text);

  const budgetMatch = text.match(/\b(?:under|below|max(?:imum)?|budget|<=?)\s*\$?\s*(\d{2,5})\b/i);
  const maxPriceUsd = budgetMatch?.[1] ? Number.parseInt(budgetMatch[1], 10) : undefined;

  const travelersMatch = text.match(/\b(\d)\s*(?:travelers?|passengers?|guests?|people|adults?)\b/i);
  const travelers = travelersMatch?.[1]
    ? Math.max(1, Math.min(6, Number.parseInt(travelersMatch[1], 10)))
    : 1;

  const travelerHint = extractTravelerHint(text);

  return {
    intent: {
      category,
      origin,
      destination,
      departDate: category === "flight" ? startDate : undefined,
      returnDate: category === "flight" ? endDate : undefined,
      checkInDate: category === "hotel" ? startDate : undefined,
      checkOutDate: category === "hotel" ? endDate : undefined,
      travelers,
      maxPriceUsd,
      refundableOnly,
      notes: text.trim(),
    },
    travelerHint,
    usage: {
      promptTokens: 0,
      completionTokens: 0,
      model,
    },
    source: "deterministic_fallback",
  };
}

function estimateTokenCount(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}

/**
 * Sends an outbound SMS via Telnyx Messaging API (`POST /v2/messages`) or ACP `TELNYX` binding.
 * Logs and returns a simulated receipt when `simulationMode` is active or credentials are unset.
 */
export async function sendOutboundSms(params: SendSmsParams): Promise<SendSmsResult> {
  const segments = estimateSmsSegments(params.text);

  if (params.simulationMode) {
    const messageId = `sim-sms-${Date.now()}-${crypto.randomUUID().slice(0, 8)}`;
    console.log(`[errand-agent][SIMULATED SMS -> ${params.to}] ${params.text}`);
    return { messageId, simulated: true, segments, text: params.text };
  }

  if (params.telnyxClient && params.from) {
    const response = (await params.telnyxClient.messages.send({
      from: params.from,
      to: params.to,
      text: params.text,
      ...(params.messagingProfileId ? { messaging_profile_id: params.messagingProfileId } : {}),
    })) as { data?: { id?: string }; id?: string };

    const messageId = response?.data?.id ?? response?.id ?? `telnyx-sms-${Date.now()}`;
    return { messageId, simulated: false, segments, text: params.text };
  }

  if (params.apiKey && params.from) {
    const res = await fetch(`${params.apiBaseUrl}/messages`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${params.apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from: params.from,
        to: params.to,
        text: params.text,
        ...(params.messagingProfileId ? { messaging_profile_id: params.messagingProfileId } : {}),
      }),
    });

    if (!res.ok) {
      const errBody = await res.text().catch(() => "");
      throw new Error(
        `Telnyx Messaging API error (${res.status} ${res.statusText}): ${errBody.slice(0, 200)}`,
      );
    }

    const payload = (await res.json()) as { data?: { id?: string }; id?: string };
    const messageId = payload?.data?.id ?? payload?.id ?? `telnyx-sms-${Date.now()}`;
    return { messageId, simulated: false, segments, text: params.text };
  }

  const messageId = `local-sms-${Date.now()}-${crypto.randomUUID().slice(0, 8)}`;
  console.log(`[errand-agent][LOCAL SMS LOG -> ${params.to}] ${params.text}`);
  return { messageId, simulated: true, segments, text: params.text };
}
